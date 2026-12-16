"""Export all analysed positions as static JSON for the explorer in `web/`."""

import logging
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import msgspec

from dfrc_analysis.analysis.results import AnalysisMeta
from dfrc_analysis.positions.positions import (
    build_dfrc_board,
    chess960_to_dfrc_uid,
    dfrc_to_chess960_uids,
    get_chess960_position,
)
from dfrc_analysis.positions.siblings import (
    count_symmetry_types,
    operation_code,
    sibling_group_of,
    symmetry_type,
)
from dfrc_analysis.sharpness.params import ParamValue, resolve_params
from dfrc_analysis.sharpness.playability import (
    Shape,
    forgiveness,
    playability,
    quadratic_balance,
)
from dfrc_analysis.sharpness.registry import find_variant
from dfrc_analysis.sharpness.tree import Tree
from dfrc_analysis.sharpness.variants import combine_colours
from dfrc_analysis.web.loader import KEY_SEPARATOR, iter_analyses, tree_from_data

logger = logging.getLogger(__name__)

ANALYSIS_DIR: Final = Path("analysis")
RESULTS_DIR: Final = Path("results")
OUT_DIR: Final = Path("web/public/data")
FIXTURE_PATH: Final = Path("web/src/siblings.fixture.json")
SCORE_FIXTURE_PATH: Final = Path("web/src/scores.fixture.json")

# The score definition: written to meta.json; the browser computes balance, total
# sharpness and playability from it (web/src/scores.ts is the port of the formulas).
SCORE_VARIANT: Final = "line_traps"
BALANCE_ZERO_AT: Final = 50  # cp; balance = 1 - (eval / 50)^2, so 0.75 at 25 cp
FORGIVENESS_GOOD: Final = 0.0
FORGIVENESS_CAP: Final = 1.0
FORGIVENESS_SHAPE: Final[Shape] = "linear"

SHARP_SCALE: Final = 100  # sharpness is stored as whole hundredths
FIRST_PAGE_SIZE: Final = 25  # PAGE_SIZE in web/src/components/PositionsTable.tsx

CONFIG_PRIORITY: Final = ("XS", "S", "S2", "REF")  # lowest first; others rank below
FIXTURE_IDS: Final = (
    518,
    498255,
    534,
    513584,
    497722,
    123988,
    0,
    1,
    959,
    960,
    1477,
    12345,
    40279,
    100000,
    250000,
    330000,
    500000,
    700000,
    900000,
    921599,
)
SCORE_FIXTURE_EVALS: Final = (  # (cp, mate)
    (None, None),
    (0, None),
    (13, None),
    (-25, None),
    (49, None),
    (50, None),
    (-120, None),
    (None, 3),
)
SCORE_FIXTURE_SHARPS: Final = (None, 0, 3, 50, 97, 100)

type RunKey = tuple[str, str, str | None]  # (run name, config, engine)


@dataclass(frozen=True)
class Analysed:
    """One result file with its run name, config id and optional metadata."""

    run: str  # "" for flat files
    cfg_id: str
    meta: AnalysisMeta | None
    tree: Tree


@dataclass(frozen=True)
class PositionRow:
    """One exported position; field order is the column order."""

    id: int
    cp: int | None
    mate: int | None
    sw: int | None
    sb: int | None
    run: int


class PositionTable(msgspec.Struct, frozen=True):
    """Columnar positions: one list per column, all of the same length.

    `sw` and `sb` are White's and Black's sharpness in whole hundredths (0-100);
    `run` indexes `ExportMeta.runs`.
    """

    id: list[int]
    cp: list[int | None]
    mate: list[int | None]
    sw: list[int | None]
    sb: list[int | None]
    run: list[int]


class RunInfo(msgspec.Struct, frozen=True):
    """One run (name, config, engine) and the timestamp range of its exported positions."""

    name: str
    config: str
    engine: str | None
    analysed_from: str | None
    analysed_to: str | None


class ScoreDefinition(msgspec.Struct, frozen=True):
    variant: str
    params: dict[str, ParamValue]
    balance_zero_at: int
    forgiveness_good: float
    forgiveness_cap: float
    forgiveness_shape: Shape


class ExportMeta(msgspec.Struct, frozen=True):
    generated_at: str  # UTC ISO 8601
    n_positions: int
    configs: dict[str, int]
    symmetry: dict[str, int]
    runs: list[RunInfo]
    score: ScoreDefinition


class SiblingFixture(msgspec.Struct, frozen=True):
    """Expected sibling data of one id, for the TypeScript parity check."""

    dfrc_id: int
    white_id: int
    black_id: int
    white: str
    black: str
    symmetry: str
    group_id: int
    op_code: str
    members: list[int]
    codes: list[tuple[str, int]]  # (code, id) in OPERATION_CODES order
    fen: str


@dataclass(frozen=True)
class RowScores:
    """Scores the browser derives from the stored values."""

    balance: float | None
    sharp_total: float | None
    playability: float | None


class ScoreCase(msgspec.Struct, frozen=True):
    """Stored values of one position and the scores computed from them."""

    cp: int | None
    mate: int | None
    sw: int | None
    sb: int | None
    balance: float | None
    sharp_total: float | None
    playability: float | None


class ScoreFixture(msgspec.Struct, frozen=True):
    """Expected scores for the TypeScript parity check (web/scripts/check-scores.ts)."""

    score: ScoreDefinition
    cases: list[ScoreCase]


def score_definition() -> ScoreDefinition:
    variant = find_variant(SCORE_VARIANT)
    return ScoreDefinition(
        variant=variant.name,
        params=resolve_params(variant.params, {}),
        balance_zero_at=BALANCE_ZERO_AT,
        forgiveness_good=FORGIVENESS_GOOD,
        forgiveness_cap=FORGIVENESS_CAP,
        forgiveness_shape=FORGIVENESS_SHAPE,
    )


def row_scores(
    cp: int | None,
    mate: int | None,
    sw: int | None,
    sb: int | None,
    definition: ScoreDefinition,
) -> RowScores:
    """Balance, total sharpness and playability from the stored (rounded) values."""
    balance = quadratic_balance(cp, mate, definition.balance_zero_at)
    white = None if sw is None else sw / SHARP_SCALE
    black = None if sb is None else sb / SHARP_SCALE
    total = combine_colours(white, black, str(definition.params["combine"]))
    forgiving = forgiveness(
        total,
        definition.forgiveness_good,
        definition.forgiveness_cap,
        definition.forgiveness_shape,
    )
    # without sharpness (root-only tree) playability() returns 0.0 when balance is known
    return RowScores(balance, total, playability(balance, forgiving))


def _priority(result: Analysed) -> tuple[int, str, str]:
    """Larger config first, then newest timestamp (missing = oldest), then run name."""
    rank = (
        CONFIG_PRIORITY.index(result.cfg_id) if result.cfg_id in CONFIG_PRIORITY else -1
    )
    stamp = result.meta.timestamp if result.meta else ""
    return rank, stamp, result.run


def _dfrc_id(result: Analysed) -> int:
    return chess960_to_dfrc_uid(result.tree.white_id, result.tree.black_id)


def _run_key(result: Analysed) -> RunKey:
    return result.run, result.cfg_id, result.meta.engine if result.meta else None


def _run_order(key: RunKey) -> tuple[str, str, str]:
    return key[0], key[1], key[2] or ""


def _run_info(key: RunKey, stamps: list[str]) -> RunInfo:
    name, config, engine = key
    return RunInfo(name, config, engine, min(stamps, default=None), max(stamps, default=None))


def _points(sharpness: float | None) -> int | None:
    return None if sharpness is None else round(sharpness * SHARP_SCALE)


def _row(best: Analysed, run: int, definition: ScoreDefinition) -> PositionRow:
    root = best.tree.root
    sharp = find_variant(definition.variant).compute(best.tree, definition.params)
    return PositionRow(
        id=_dfrc_id(best),
        cp=root.eval_cp,
        mate=root.mate,
        sw=_points(sharp.white),
        sb=_points(sharp.black),
        run=run,
    )


def build_table(results: Iterable[Analysed]) -> tuple[PositionTable, list[RunInfo]]:
    """One row per DFRC id (largest config, then newest result), sorted by id, and the run table."""
    by_id: dict[int, list[Analysed]] = {}
    for result in results:
        by_id.setdefault(_dfrc_id(result), []).append(result)
    winners = [max(group, key=_priority) for _, group in sorted(by_id.items())]

    stamps: dict[RunKey, list[str]] = {}
    for winner in winners:
        run_stamps = stamps.setdefault(_run_key(winner), [])
        if winner.meta:
            run_stamps.append(winner.meta.timestamp)
    keys = sorted(stamps, key=_run_order)
    run_index = {key: i for i, key in enumerate(keys)}
    runs = [_run_info(key, stamps[key]) for key in keys]

    definition = score_definition()
    rows = [_row(w, run_index[_run_key(w)], definition) for w in winners]
    table = PositionTable(
        **{
            name: [getattr(row, name) for row in rows]
            for name in PositionTable.__struct_fields__
        },
    )
    return table, runs


def first_page(table: PositionTable) -> PositionTable:
    """The rows of the explorer's first page: no sort set means ascending id, as `table` is."""
    return PositionTable(
        **{
            name: getattr(table, name)[:FIRST_PAGE_SIZE]
            for name in PositionTable.__struct_fields__
        },
    )


def build_meta(
    table: PositionTable, runs: list[RunInfo], generated_at: str
) -> ExportMeta:
    symmetry = count_symmetry_types(table.id)
    return ExportMeta(
        generated_at=generated_at,
        n_positions=len(table.id),
        configs=dict(sorted(Counter(runs[i].config for i in table.run).items())),
        symmetry=dict(symmetry),
        runs=runs,
        score=score_definition(),
    )


def sibling_fixture(ids: Iterable[int]) -> list[SiblingFixture]:
    """Sibling data of `ids` as computed by Python, the reference for siblings.ts."""
    fixtures = []
    for dfrc_id in ids:
        white_id, black_id = dfrc_to_chess960_uids(dfrc_id)
        group = sibling_group_of(dfrc_id)
        fixtures.append(
            SiblingFixture(
                dfrc_id=dfrc_id,
                white_id=white_id,
                black_id=black_id,
                white=get_chess960_position(white_id),
                black=get_chess960_position(black_id),
                symmetry=symmetry_type(dfrc_id),
                group_id=group.group_id,
                op_code=operation_code(dfrc_id),
                members=list(group.members),
                codes=[(code, i) for code, i in group.codes],
                fen=build_dfrc_board(white_id, black_id).fen(),
            ),
        )
    return fixtures


def score_fixture() -> ScoreFixture:
    """Scores of a grid of stored values as computed by Python, the reference for scores.ts."""
    definition = score_definition()
    cases = []
    for cp, mate in SCORE_FIXTURE_EVALS:
        for sw in SCORE_FIXTURE_SHARPS:
            for sb in SCORE_FIXTURE_SHARPS:
                scores = row_scores(cp, mate, sw, sb, definition)
                cases.append(
                    ScoreCase(
                        cp=cp,
                        mate=mate,
                        sw=sw,
                        sb=sb,
                        balance=scores.balance,
                        sharp_total=scores.sharp_total,
                        playability=scores.playability,
                    ),
                )
    return ScoreFixture(definition, cases)


def load_results(analysis_dir: Path, results_dir: Path | None = None) -> list[Analysed]:
    """Decode every result under `analysis_dir` and the packed parts in `results_dir` once, with its metadata."""
    results = []
    for key, data, file_name in iter_analyses(analysis_dir, results_dir):
        run = key.rpartition(KEY_SEPARATOR)[0]
        tree = tree_from_data(data, key, file_name)
        results.append(Analysed(run, data.params.cfg_id, data.meta, tree))
    return results


def export(
    analysis_dir: Path,
    out_dir: Path,
    results_dir: Path | None = None,
) -> ExportMeta:
    """Write `positions.json`, `first-page.json` and `meta.json` into `out_dir`."""
    table, runs = build_table(load_results(analysis_dir, results_dir))
    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    meta = build_meta(table, runs, generated_at)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "positions.json").write_bytes(msgspec.json.encode(table))
    (out_dir / "first-page.json").write_bytes(msgspec.json.encode(first_page(table)))
    (out_dir / "meta.json").write_bytes(msgspec.json.encode(meta))
    logger.info("Exported %d positions to %s", meta.n_positions, out_dir)
    return meta


def write_sibling_fixture(path: Path, ids: Iterable[int]) -> None:
    encoded = msgspec.json.encode(sibling_fixture(ids))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(msgspec.json.format(encoded, indent=2) + b"\n")


def write_score_fixture(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(msgspec.json.encode(score_fixture()) + b"\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    export(ANALYSIS_DIR, OUT_DIR, RESULTS_DIR)
    write_sibling_fixture(FIXTURE_PATH, FIXTURE_IDS)
    write_score_fixture(SCORE_FIXTURE_PATH)


if __name__ == "__main__":
    main()
