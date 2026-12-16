import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
from dfrc_analysis.studies.s2 import S2_POSITIONS, S2Position, load_s2
from dfrc_analysis.studies.store import (
    RESULTS_DIR,
    StudyManifest,
    append_record,
    pending,
    read_records,
    results_path,
)

logger = logging.getLogger(__name__)

INFO = chess.engine.INFO_BASIC | chess.engine.INFO_SCORE | chess.engine.INFO_PV
MULTIPV = 5
REFERENCE_DEPTH = 40
REFERENCE_MULTIPV = 1
REPEAT_DEPTH = 30
# (depth, repeat) of the cheap searches, longest first
CHEAP_SEARCHES = ((35, 0), (30, 0), (30, 1), (25, 0), (20, 0))
ALL_SEARCHES = ((REFERENCE_DEPTH, 0), *CHEAP_SEARCHES)
CUTOFF_BAND = (18, 58)
BALANCE_CUTOFFS = (25, 50)
S2_NOISE_CP = 4
MIN_COMPARED = 1

D40Scope = Literal["subset", "all"]

RECORD_SCHEMA = {
    "id": pl.Int64,
    "depth": pl.Int64,
    "repeat": pl.Int64,
    "ranks": pl.List(
        pl.Struct({"move": pl.String, "cp": pl.Int64, "mate": pl.Int64}),
    ),
    "nodes": pl.Int64,
    "time_s": pl.Float64,
    "seldepth": pl.Int64,
    "engine": pl.String,
}
BEST_SCHEMA = {
    "id": pl.Int64,
    "depth": pl.Int64,
    "repeat": pl.Int64,
    "move": pl.String,
    "cp": pl.Int64,
    "score": pl.Int64,
    "nodes": pl.Int64,
    "time_s": pl.Float64,
}


class Rank(msgspec.Struct, frozen=True):
    """One multipv line: first move and its White-POV score."""

    move: str
    cp: int | None
    mate: int | None


class DepthRecord(msgspec.Struct, frozen=True):
    """One finished search of a position."""

    id: int
    depth: int
    repeat: int
    ranks: tuple[Rank, ...]
    nodes: int | None
    time_s: float | None
    seldepth: int | None
    engine: str


@dataclass(frozen=True)
class DepthJob:
    """One search to run; (id, depth, repeat) identifies its stored result."""

    id: int
    depth: int
    repeat: int


def record_job(record: DepthRecord) -> DepthJob:
    """The job a stored record answers."""
    return DepthJob(record.id, record.depth, record.repeat)


def in_cutoff_band(cp: int | None) -> bool:
    """Whether an evaluation is close enough to the balance cutoffs for a verdict to flip."""
    return cp is not None and CUTOFF_BAND[0] <= abs(cp) <= CUTOFF_BAND[1]


def depth_jobs(
    ids: Sequence[int],
    s2: Mapping[int, S2Position],
    d40: D40Scope,
) -> list[DepthJob]:
    """Cheap searches (longest first) for all ids, then depth 40 for the cutoff band, then the rest if `all`."""
    cheap = [DepthJob(i, d, r) for d, r in CHEAP_SEARCHES for i in ids]
    band = [i for i in ids if in_cutoff_band(s2[i].cp if i in s2 else None)]
    in_band = set(band)
    rest = [i for i in ids if i not in in_band]
    reference_ids = band if d40 == "subset" else band + rest
    return cheap + [DepthJob(i, REFERENCE_DEPTH, 0) for i in reference_ids]


async def search(engine: StockfishEvaluator, job: DepthJob) -> DepthRecord:
    """Run one search from a cleared hash (a new game key makes python-chess send ucinewgame)."""
    board = build_dfrc_board(*dfrc_to_chess960_uids(job.id))
    multipv = REFERENCE_MULTIPV if job.depth == REFERENCE_DEPTH else MULTIPV
    infos = await engine.engine.analyse(
        board,
        chess.engine.Limit(depth=job.depth),
        multipv=multipv,
        game=object(),
        info=INFO,
    )
    candidates = [candidate_from_info(info) for info in infos]
    return DepthRecord(
        id=job.id,
        depth=job.depth,
        repeat=job.repeat,
        ranks=tuple(Rank(c.move, c.cp, c.mate) for c in candidates),
        nodes=max((i["nodes"] for i in infos if "nodes" in i), default=None),
        time_s=max((i["time"] for i in infos if "time" in i), default=None),
        seldepth=max((i["seldepth"] for i in infos if "seldepth" in i), default=None),
        engine=engine.name,
    )


def run_depth(
    manifest: StudyManifest,
    settings: EngineSettings,
    d40: D40Scope,
    results_dir: Path = RESULTS_DIR,
    s2_path: Path = S2_POSITIONS,
) -> None:
    """Run the searches of the study that have no stored result yet."""
    path = results_path(manifest.name, results_dir)
    done = {record_job(r) for r in read_records(path, DepthRecord)}
    jobs = pending(depth_jobs(manifest.ids, load_s2(s2_path), d40), done)
    logger.info("%s: %d searches to run, %d already stored", manifest.name, len(jobs), len(done))
    with tqdm(total=len(jobs), unit="search", desc=manifest.name) as bar:

        def save(record: DepthRecord) -> None:
            append_record(path, record)
            bar.update(1)

        run_jobs(jobs, search, save, settings)


def best_rows(records: Sequence[DepthRecord]) -> pl.DataFrame:
    """One row per search with its best move; `score` counts a mate as +-10000 cp."""
    return pl.DataFrame(
        [
            {
                "id": r.id,
                "depth": r.depth,
                "repeat": r.repeat,
                "move": r.ranks[0].move,
                "cp": r.ranks[0].cp,
                "score": eval_cp(r.ranks[0].cp, r.ranks[0].mate),
                "nodes": r.nodes,
                "time_s": r.time_s,
            }
            for r in records
        ],
        schema=BEST_SCHEMA,
    )


def flipped(cutoff: int) -> pl.Expr:
    """Number of positions whose |score| <= cutoff verdict differs from the reference's."""
    return (
        (pl.col("score").abs() <= cutoff) != (pl.col("score_ref").abs() <= cutoff)
    ).sum().alias(f"flips_{cutoff}")


def compare_to_deepest(first: pl.DataFrame) -> pl.DataFrame:
    """Per depth: error against each id's deepest available depth, and the ids' reference depths."""
    ref = (
        first.sort("depth")
        .group_by("id")
        .last()
        .select(
            "id",
            pl.col("depth").alias("depth_ref"),
            pl.col("move").alias("move_ref"),
            pl.col("cp").alias("cp_ref"),
            pl.col("score").alias("score_ref"),
        )
    )
    error = (pl.col("cp") - pl.col("cp_ref")).abs()
    return (
        first.join(ref, on="id")
        .filter(pl.col("depth") < pl.col("depth_ref"))
        .group_by("depth")
        .agg(
            pl.len().alias("n"),
            error.median().alias("median_dcp"),
            error.quantile(0.9).alias("p90_dcp"),
            (pl.col("move") == pl.col("move_ref")).sum().alias("same_move"),
            *(flipped(c) for c in BALANCE_CUTOFFS),
        )
        .sort("depth")
    )


def repeat_noise(frame: pl.DataFrame) -> pl.DataFrame:
    """Per depth: difference between the first search and its repeat."""
    pairs = frame.filter(pl.col("repeat") == 0).join(
        frame.filter(pl.col("repeat") == 1),
        on=["id", "depth"],
        suffix="_again",
    )
    error = (pl.col("cp") - pl.col("cp_again")).abs()
    return (
        pairs.group_by("depth")
        .agg(
            pl.len().alias("n"),
            error.median().alias("median_dcp"),
            error.quantile(0.9).alias("p90_dcp"),
            (pl.col("nodes") == pl.col("nodes_again")).sum().alias("identical"),
        )
        .sort("depth")
    )


def depth_row(frame: pl.DataFrame, depth: int) -> dict | None:
    """The single row of a per-depth frame, or None."""
    rows = frame.filter(pl.col("depth") == depth)
    return rows.row(0, named=True) if rows.height else None


def depth_conclusions(
    stats: pl.DataFrame,
    noise: pl.DataFrame,
    n_ids: int,
    n_reference: int,
) -> list[str]:
    """Plain statements derived from the numbers."""
    lines = [
        f"Depth {REFERENCE_DEPTH} is available for {n_reference} of {n_ids} ids; "
        "the other ids are compared with their deepest available depth.",
    ]
    at_repeat = depth_row(stats, REPEAT_DEPTH)
    if at_repeat and at_repeat["n"] >= MIN_COMPARED:
        n = at_repeat["n"]
        lines += [
            f"Depth {REPEAT_DEPTH} changes the +-{c} verdict for "
            f"{at_repeat[f'flips_{c}']} of {n} positions compared with the deepest available depth."
            for c in BALANCE_CUTOFFS
        ]
        lines.append(
            f"Depth {REPEAT_DEPTH} picks a different best move than the deepest available depth "
            f"for {n - at_repeat['same_move']} of {n} positions.",
        )
        median = at_repeat["median_dcp"]
        if median is not None:
            relation = "at or below" if median <= S2_NOISE_CP else "above"
            lines.append(
                f"Median |dcp| of depth {REPEAT_DEPTH} against the deepest depth is {median:.1f} cp "
                f"(p90 {fmt(at_repeat['p90_dcp'], '.1f')}), {relation} the measured run-to-run noise "
                f"of {S2_NOISE_CP} cp.",
            )
    settled = [
        row["depth"]
        for row in stats.iter_rows(named=True)
        if row["median_dcp"] is not None and row["median_dcp"] <= S2_NOISE_CP
    ]
    lines.append(
        f"Smallest tested depth with median |dcp| <= {S2_NOISE_CP} cp against the deepest depth: "
        f"{min(settled) if settled else 'none'}.",
    )
    again = depth_row(noise, REPEAT_DEPTH)
    if again:
        lines.append(
            f"Repeat noise at depth {REPEAT_DEPTH}: median {fmt(again['median_dcp'], '.1f')} cp "
            f"(p90 {fmt(again['p90_dcp'], '.1f')}); {again['identical']} of {again['n']} "
            "repeats searched exactly the same nodes.",
        )
    return lines


def depth_report(
    records: Sequence[DepthRecord],
    manifest: StudyManifest,
    generated: str,
) -> str:
    """Markdown report of a depth study, built only from the loaded results."""
    header = (
        f"# {manifest.name}: depth convergence\n\n"
        f"- Date: {generated}\n"
        f"- Engine: {', '.join(sorted({r.engine for r in records})) or '-'}\n"
        f"- Note: {manifest.note}\n"
        f"- Ids: {len(manifest.ids)}\n\n"
    )
    ids = set(manifest.ids)
    frame = best_rows([r for r in records if r.id in ids])
    if frame.is_empty():
        return header + "No results yet.\n"
    first = frame.filter(pl.col("repeat") == 0)
    stats = compare_to_deepest(first)
    noise = repeat_noise(frame)
    coverage = [
        (
            str(depth),
            str(repeat),
            str(frame.filter((pl.col("depth") == depth) & (pl.col("repeat") == repeat)).height),
        )
        for depth, repeat in ALL_SEARCHES
    ]
    n_reference = first.filter(pl.col("depth") == REFERENCE_DEPTH).height
    times = first.group_by("depth").agg(pl.col("time_s").median().alias("median_time")).sort("depth")
    table = times.join(stats, on="depth", how="left").sort("depth")
    depth_table = md_table(
        [
            "depth",
            "ids compared",
            "median abs dcp",
            "p90 abs dcp",
            "same best move %",
            *(f"flips at +-{c}" for c in BALANCE_CUTOFFS),
            "median time s",
        ],
        (
            [
                str(row["depth"]),
                fmt(row["n"]),
                fmt(row["median_dcp"], ".1f"),
                fmt(row["p90_dcp"], ".1f"),
                percent(None if row["n"] is None else row["same_move"] / row["n"]),
                *(fmt(row[f"flips_{c}"]) for c in BALANCE_CUTOFFS),
                fmt(row["median_time"], ".1f"),
            ]
            for row in table.iter_rows(named=True)
        ),
    )
    noise_table = md_table(
        ["depth", "pairs", "median abs dcp", "p90 abs dcp", "identical searches"],
        (
            [
                str(row["depth"]),
                str(row["n"]),
                fmt(row["median_dcp"], ".1f"),
                fmt(row["p90_dcp"], ".1f"),
                str(row["identical"]),
            ]
            for row in noise.iter_rows(named=True)
        ),
    )
    conclusions = "\n".join(
        f"- {line}" for line in depth_conclusions(stats, noise, len(ids), n_reference)
    )
    return (
        header
        + "## Coverage\n\n"
        + md_table(["depth", "repeat", "ids searched"], coverage)
        + "\n## Error against the deepest available depth (best move, White POV)\n\n"
        + "Mate scores are left out of the cp errors and count as +-10000 for verdicts.\n\n"
        + depth_table
        + "\n## Repeat noise\n\n"
        + noise_table
        + "\n## Conclusion\n\n"
        + conclusions
        + "\n"
    )
