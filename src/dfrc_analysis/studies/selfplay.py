import hashlib
import logging
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import chess.engine
import msgspec
import polars as pl
from tqdm import tqdm

from dfrc_analysis.analysis.engine import StockfishEvaluator, candidate_from_info
from dfrc_analysis.positions.positions import build_dfrc_board, dfrc_to_chess960_uids
from dfrc_analysis.studies.pool import EngineSettings, eval_cp, run_jobs
from dfrc_analysis.studies.report import fmt, md_table, percent
from dfrc_analysis.studies.s2 import S2_POSITIONS, S2Position, load_s2, root_eval
from dfrc_analysis.studies.store import (
    RESULTS_DIR,
    StudyManifest,
    append_record,
    pending,
    read_records,
    results_path,
)

logger = logging.getLogger(__name__)

Strength = Literal["strong", "weak"]
Verdict = tuple[str, str]

INFO = chess.engine.INFO_SCORE | chess.engine.INFO_PV
STRONG_NODES = 100_000
WEAK_NODES = 2_000
DEFAULT_GAMES = 100
OPENING_RANDOM_PLIES = 6
RANDOM_MARGIN_CP = 25
OPENING_MULTIPV = 5
RECORDED_OPENING_PLIES = 12
MAX_PLIES = 300
RESIGN_CP = 1000
RESIGN_PLIES = 4
DRAW_CP = 10
DRAW_PLIES = 10
DRAW_AFTER_PLY = 80
WILSON_Z = 1.96
STRONG_RHO = 0.7
MODERATE_RHO = 0.4
MIN_CORRELATED = 3
DRAW_RESULT = "1/2-1/2"
RECORD_SCHEMA = {
    "id": pl.Int64,
    "strength": pl.String,
    "game": pl.Int64,
    "seed": pl.Int64,
    "nodes": pl.Int64,
    "result": pl.String,
    "termination": pl.String,
    "plies": pl.Int64,
    "opening": pl.List(pl.String),
    "random_moves": pl.List(pl.String),
    "engine": pl.String,
}


class GameRecord(msgspec.Struct, frozen=True):
    """One finished game of an id at one strength."""

    id: int
    strength: Strength
    game: int
    seed: int
    nodes: int
    result: str
    termination: str
    plies: int
    opening: tuple[str, ...]
    random_moves: tuple[str, ...]
    engine: str


@dataclass(frozen=True)
class GameJob:
    """One game to play; (id, strength, game) identifies its stored result."""

    id: int
    strength: Strength
    game: int


@dataclass(frozen=True)
class PlayConfig:
    """Node budgets per strength and how the opening is randomised."""

    strong_nodes: int = STRONG_NODES
    weak_nodes: int = WEAK_NODES
    opening_plies: int = OPENING_RANDOM_PLIES
    margin_cp: int = RANDOM_MARGIN_CP


@dataclass(frozen=True)
class Adjudication:
    """Running counters of the adjudication rules; `side` is +1 White, -1 Black, 0 nobody."""

    side: int = 0
    decisive_plies: int = 0
    level_plies: int = 0


def strength_nodes(config: PlayConfig) -> dict[Strength, int]:
    """Node budget per move of each strength."""
    return {"strong": config.strong_nodes, "weak": config.weak_nodes}


def record_job(record: GameRecord) -> GameJob:
    """The job a stored record answers."""
    return GameJob(record.id, record.strength, record.game)


def game_jobs(
    ids: Sequence[int],
    games: int,
    nodes: Mapping[Strength, int],
) -> list[GameJob]:
    """Costliest strength first; within a strength game by game, so a partial run covers every id evenly."""
    by_cost = sorted(nodes, key=lambda s: nodes[s], reverse=True)
    return [GameJob(i, s, g) for s in by_cost for g in range(games) for i in ids]


def game_seed(job: GameJob) -> int:
    """Stable 63-bit seed of one game."""
    digest = hashlib.sha256(f"{job.id}:{job.strength}:{job.game}".encode()).digest()
    return int.from_bytes(digest[:8]) >> 1


def pick_opening_move(
    scores: Sequence[tuple[str, int]],
    margin_cp: int,
    rng: random.Random,
) -> str:
    """Uniform choice among moves within the margin of the best; `scores` are mover-POV, best first."""
    best = scores[0][1]
    return rng.choice([move for move, score in scores if score >= best - margin_cp])


def adjudicate(
    state: Adjudication,
    ply: int,
    score_cp: int,
) -> tuple[Adjudication, Verdict | None]:
    """Feed the White-POV search score before move number `ply`; returns the new state and a (result, termination) verdict."""
    side = (score_cp >= RESIGN_CP) - (score_cp <= -RESIGN_CP)
    decisive = state.decisive_plies + 1 if side and side == state.side else int(side != 0)
    level = state.level_plies + 1 if ply > DRAW_AFTER_PLY and abs(score_cp) <= DRAW_CP else 0
    new = Adjudication(side, decisive, level)
    if decisive >= RESIGN_PLIES:
        return new, ("1-0" if side > 0 else "0-1", "resign")
    if level >= DRAW_PLIES:
        return new, (DRAW_RESULT, "draw_adjudication")
    return new, None


def mover_scores(board: chess.Board, candidates: Sequence[tuple[str, int]]) -> list[tuple[str, int]]:
    """Turn White-POV scores into the side to move's point of view."""
    sign = 1 if board.turn == chess.WHITE else -1
    return [(move, sign * score) for move, score in candidates]


async def play_game(
    engine: StockfishEvaluator,
    job: GameJob,
    config: PlayConfig,
) -> GameRecord:
    """Play one game with a single engine on both sides, from an empty hash."""
    seed = game_seed(job)
    rng = random.Random(seed)
    nodes = strength_nodes(config)[job.strength]
    limit = chess.engine.Limit(nodes=nodes)
    board = build_dfrc_board(*dfrc_to_chess960_uids(job.id))
    key = object()
    state = Adjudication()
    result, termination = DRAW_RESULT, "max_plies"
    while True:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            result, termination = outcome.result(), outcome.termination.name.lower()
            break
        ply = len(board.move_stack)
        if ply >= MAX_PLIES:
            break
        in_opening = ply < config.opening_plies
        infos = await engine.engine.analyse(
            board,
            limit,
            multipv=OPENING_MULTIPV if in_opening else 1,
            game=key,
            info=INFO,
        )
        lines = [candidate_from_info(info) for info in infos]
        state, verdict = adjudicate(state, ply, eval_cp(lines[0].cp, lines[0].mate))
        if verdict is not None:
            result, termination = verdict
            break
        if in_opening:
            scored = [(c.move, eval_cp(c.cp, c.mate)) for c in lines]
            move = pick_opening_move(mover_scores(board, scored), config.margin_cp, rng)
        else:
            move = lines[0].move
        board.push_uci(move)
    moves = tuple(m.uci() for m in board.move_stack)
    return GameRecord(
        id=job.id,
        strength=job.strength,
        game=job.game,
        seed=seed,
        nodes=nodes,
        result=result,
        termination=termination,
        plies=len(moves),
        opening=moves[:RECORDED_OPENING_PLIES],
        random_moves=moves[: config.opening_plies],
        engine=engine.name,
    )


def run_selfplay(
    manifest: StudyManifest,
    settings: EngineSettings,
    games: int,
    config: PlayConfig,
    results_dir: Path = RESULTS_DIR,
) -> None:
    """Play the games of the study that have no stored result yet."""
    path = results_path(manifest.name, results_dir)
    done = {record_job(r) for r in read_records(path, GameRecord)}
    jobs = pending(game_jobs(manifest.ids, games, strength_nodes(config)), done)
    logger.info("%s: %d games to play, %d already stored", manifest.name, len(jobs), len(done))
    with tqdm(total=len(jobs), unit="game", desc=manifest.name) as bar:

        def save(record: GameRecord) -> None:
            append_record(path, record)
            bar.update(1)

        run_jobs(jobs, partial(play_game, config=config), save, settings)


def wilson_interval(points: float, games: int, z: float = WILSON_Z) -> tuple[float, float]:
    """Wilson score interval of a score of `points` out of `games` (a draw counts half)."""
    p = points / games
    denominator = 1 + z * z / games
    centre = (p + z * z / (2 * games)) / denominator
    half = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def game_frame(records: Sequence[GameRecord]) -> pl.DataFrame:
    """Result columns of the games."""
    return pl.DataFrame(
        [
            {
                "id": r.id,
                "strength": r.strength,
                "result": r.result,
                "termination": r.termination,
                "plies": r.plies,
            }
            for r in records
        ],
        schema={
            "id": pl.Int64,
            "strength": pl.String,
            "result": pl.String,
            "termination": pl.String,
            "plies": pl.Int64,
        },
    )


def outcome_rates(games: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Games, White score, draw rate and decisive rate per group."""
    return (
        games.group_by(by)
        .agg(
            pl.len().alias("n"),
            (pl.col("result") == "1-0").sum().alias("white_wins"),
            (pl.col("result") == "0-1").sum().alias("black_wins"),
        )
        .with_columns(
            decisive=(pl.col("white_wins") + pl.col("black_wins")) / pl.col("n"),
            points=pl.col("white_wins")
            + 0.5 * (pl.col("n") - pl.col("white_wins") - pl.col("black_wins")),
        )
        .with_columns(
            score=pl.col("points") / pl.col("n"),
            draw=1 - pl.col("decisive"),
        )
        .sort(by)
    )


def s2_frame(ids: Sequence[int], s2: Mapping[int, S2Position]) -> pl.DataFrame:
    """S2 root eval (mate as +-10000 cp) and the larger side's sharpness (0-1) per id."""
    rows = []
    for id_ in ids:
        position = s2.get(id_)
        sharps = (
            []
            if position is None
            else [s for s in (position.sw, position.sb) if s is not None]
        )
        rows.append(
            {
                "id": id_,
                "cp": root_eval(position),
                "sharp": max(sharps) / 100 if sharps else None,
            },
        )
    return pl.DataFrame(rows, schema={"id": pl.Int64, "cp": pl.Int64, "sharp": pl.Float64})


def spearman(frame: pl.DataFrame, x: str, y: str) -> tuple[float | None, int]:
    """Spearman correlation of two columns over the rows where both exist, and that row count."""
    pairs = frame.select(x, y).drop_nulls()
    if pairs.height < MIN_CORRELATED:
        return None, pairs.height
    rho = pairs.select(pl.corr(x, y, method="spearman")).item()
    return (None if rho is None or math.isnan(rho) else rho), pairs.height


def correlation_label(rho: float | None) -> str:
    """Magnitude word from fixed |rho| thresholds."""
    if rho is None:
        return "undefined"
    if abs(rho) >= STRONG_RHO:
        return "strong"
    if abs(rho) >= MODERATE_RHO:
        return "moderate"
    return "weak"


def correlation_sentence(what: str, rho: float | None, n: int) -> str:
    """One conclusion line for a correlation."""
    if rho is None:
        return f"{what}: not defined over {n} ids."
    return (
        f"{what}: Spearman rho {rho:+.2f} over {n} ids "
        f"({correlation_label(rho)}; thresholds |rho| {MODERATE_RHO} and {STRONG_RHO})."
    )


def strength_conclusions(
    strength: str,
    overall: Mapping,
    id_rows: pl.DataFrame,
    intervals: Sequence[tuple[float, float]],
) -> list[str]:
    """Conclusion lines of one strength; `intervals` are the ids' Wilson intervals."""
    excluded = sum(1 for low, high in intervals if low > 0.5 or high < 0.5)
    rho_eval, n_eval = spearman(id_rows, "cp", "score")
    rho_sharp, n_sharp = spearman(id_rows, "sharp", "decisive")
    return [
        f"{strength}: {overall['n']} games, White score {percent(overall['score'])}%, "
        f"draws {percent(overall['draw'])}%, decisive {percent(overall['decisive'])}%.",
        f"{strength}: the 95% interval of the White score excludes 50% for "
        f"{excluded} of {len(intervals)} ids.",
        f"{strength}: "
        + correlation_sentence("S2 root cp vs White score", rho_eval, n_eval),
        f"{strength}: "
        + correlation_sentence("max(sw, sb) vs decisive rate", rho_sharp, n_sharp),
    ]


def selfplay_report(
    records: Sequence[GameRecord],
    manifest: StudyManifest,
    s2: Mapping[int, S2Position],
    generated: str,
) -> str:
    """Markdown report of a self-play study, built only from the loaded results."""
    ids = set(manifest.ids)
    records = [r for r in records if r.id in ids]
    header = (
        f"# {manifest.name}: self-play\n\n"
        f"- Date: {generated}\n"
        f"- Engine: {', '.join(sorted({r.engine for r in records})) or '-'}\n"
        f"- Note: {manifest.note}\n"
        f"- Ids: {len(manifest.ids)}\n"
        f"- Node budgets per move: "
        f"{', '.join(f'{s} {n}' for s, n in sorted({(r.strength, r.nodes) for r in records}))}\n\n"
    )
    if not records:
        return header + "No results yet.\n"
    games = game_frame(records)
    sharpness = s2_frame(manifest.ids, s2)
    sections = []
    conclusions = []
    for strength in sorted({r.strength for r in records}):
        own = games.filter(pl.col("strength") == strength)
        overall = outcome_rates(own.with_columns(all=pl.lit(1)), ["all"]).row(0, named=True)
        id_rows = (
            outcome_rates(own, ["id"])
            .join(sharpness, on="id", how="left")
            .sort("cp", nulls_last=True)
        )
        rows = id_rows.to_dicts()
        intervals = [wilson_interval(row["points"], row["n"]) for row in rows]
        table = md_table(
            ["id", "games", "White score %", "95% interval %", "draw %", "decisive %", "S2 cp", "sw/sb max"],
            (
                [
                    str(row["id"]),
                    str(row["n"]),
                    percent(row["score"]),
                    f"{percent(low)}-{percent(high)}",
                    percent(row["draw"]),
                    percent(row["decisive"]),
                    fmt(row["cp"]),
                    fmt(row["sharp"], ".2f"),
                ]
                for row, (low, high) in zip(rows, intervals, strict=True)
            ),
        )
        terminations = md_table(
            ["termination", "games"],
            (
                [row["termination"], str(row["n"])]
                for row in own.group_by("termination")
                .agg(pl.len().alias("n"))
                .sort("n", descending=True)
                .iter_rows(named=True)
            ),
        )
        sections.append(
            f"## {strength}\n\n{table}\nTerminations\n\n{terminations}\n",
        )
        conclusions += strength_conclusions(strength, overall, id_rows, intervals)
    return (
        header
        + "\n".join(sections)
        + "\n## Conclusion\n\n"
        + "\n".join(f"- {line}" for line in conclusions)
        + "\n"
    )


def load_selfplay_report(
    manifest: StudyManifest,
    generated: str,
    results_dir: Path = RESULTS_DIR,
    s2_path: Path = S2_POSITIONS,
) -> str:
    """Report of the stored games of a study."""
    records = read_records(results_path(manifest.name, results_dir), GameRecord)
    return selfplay_report(records, manifest, load_s2(s2_path), generated)
