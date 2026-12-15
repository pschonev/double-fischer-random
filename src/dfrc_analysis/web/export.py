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
    group_id,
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
from dfrc_analysis.web.loader import KEY_SEPARATOR, iter_analyses, tree_from_data

logger = logging.getLogger(__name__)

ANALYSIS_DIR: Final = Path("analysis")
RESULTS_DIR: Final = Path("results")
OUT_DIR: Final = Path("web/public/data")
FIXTURE_PATH: Final = Path("web/src/siblings.fixture.json")

# The score definition: written to meta.json and shown by the page.
SCORE_VARIANT: Final = "line_traps"
BALANCE_ZERO_AT: Final = 50  # cp; balance = 1 - (eval / 50)^2, so 0.75 at 25 cp
FORGIVENESS_GOOD: Final = 0.0
FORGIVENESS_CAP: Final = 1.0
FORGIVENESS_SHAPE: Final[Shape] = "linear"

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

    dfrc_id: int
    white_id: int
    black_id: int
    white: str
    black: str
    symmetry: str
    group_id: int
    op_code: str
    root_cp: int | None
    root_mate: int | None
    balance: float | None
    sharp_white: float | None
    sharp_black: float | None
    sharp_total: float | None
    playability: float | None
    run: str
    config: str
    engine: str | None
    analysed_at: str | None
    n_results: int
    fen: str


class PositionTable(msgspec.Struct, frozen=True):
    """Columnar positions: one list per column, all of the same length."""

    dfrc_id: list[int]
    white_id: list[int]
    black_id: list[int]
    white: list[str]
    black: list[str]
    symmetry: list[str]
    group_id: list[int]
    op_code: list[str]
    root_cp: list[int | None]
    root_mate: list[int | None]
    balance: list[float | None]
    sharp_white: list[float | None]
    sharp_black: list[float | None]
    sharp_total: list[float | None]
    playability: list[float | None]
    run: list[str]
    config: list[str]
    engine: list[str | None]
    analysed_at: list[str | None]
    n_results: list[int]
    fen: list[str]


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


def _priority(result: Analysed) -> tuple[int, str, str]:
    """Larger config first, then newest timestamp (missing = oldest), then run name."""
    rank = (
        CONFIG_PRIORITY.index(result.cfg_id) if result.cfg_id in CONFIG_PRIORITY else -1
    )
    stamp = result.meta.timestamp if result.meta else ""
    return rank, stamp, result.run


def _dfrc_id(result: Analysed) -> int:
    return chess960_to_dfrc_uid(result.tree.white_id, result.tree.black_id)


def _row(best: Analysed, n_results: int, definition: ScoreDefinition) -> PositionRow:
    tree = best.tree
    dfrc_id = _dfrc_id(best)
    root = tree.root
    balance = quadratic_balance(root.eval_cp, root.mate, definition.balance_zero_at)
    sharp = find_variant(definition.variant).compute(tree, definition.params)
    forgiving = forgiveness(
        sharp.total,
        definition.forgiveness_good,
        definition.forgiveness_cap,
        definition.forgiveness_shape,
    )
    return PositionRow(
        dfrc_id=dfrc_id,
        white_id=tree.white_id,
        black_id=tree.black_id,
        white=tree.white,
        black=tree.black,
        symmetry=symmetry_type(dfrc_id),
        group_id=group_id(dfrc_id),
        op_code=operation_code(dfrc_id),
        root_cp=root.eval_cp,
        root_mate=root.mate,
        balance=balance,
        sharp_white=sharp.white,
        sharp_black=sharp.black,
        sharp_total=sharp.total,
        # a root-only tree has no sharpness; playability() then returns 0.0 (balance known)
        playability=playability(balance, forgiving),
        run=best.run,
        config=best.cfg_id,
        engine=best.meta.engine if best.meta else None,
        analysed_at=best.meta.timestamp if best.meta else None,
        n_results=n_results,
        fen=build_dfrc_board(tree.white_id, tree.black_id).fen(),
    )


def build_rows(results: Iterable[Analysed]) -> PositionTable:
    """One row per DFRC id (largest config, then newest result), sorted by id."""
    by_id: dict[int, list[Analysed]] = {}
    for result in results:
        by_id.setdefault(_dfrc_id(result), []).append(result)
    definition = score_definition()
    rows = [
        _row(max(group, key=_priority), len(group), definition)
        for _, group in sorted(by_id.items())
    ]
    return PositionTable(
        **{
            name: [getattr(row, name) for row in rows]
            for name in PositionTable.__struct_fields__
        },
    )


def build_meta(table: PositionTable, generated_at: str) -> ExportMeta:
    symmetry = count_symmetry_types(table.dfrc_id)
    return ExportMeta(
        generated_at=generated_at,
        n_positions=len(table.dfrc_id),
        configs=dict(sorted(Counter(table.config).items())),
        symmetry=dict(symmetry),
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
    """Write `positions.json` and `meta.json` into `out_dir`."""
    table = build_rows(load_results(analysis_dir, results_dir))
    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    meta = build_meta(table, generated_at)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "positions.json").write_bytes(msgspec.json.encode(table))
    (out_dir / "meta.json").write_bytes(msgspec.json.encode(meta))
    logger.info("Exported %d positions to %s", meta.n_positions, out_dir)
    return meta


def write_sibling_fixture(path: Path, ids: Iterable[int]) -> None:
    encoded = msgspec.json.encode(sibling_fixture(ids))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(msgspec.json.format(encoded, indent=2) + b"\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    export(ANALYSIS_DIR, OUT_DIR, RESULTS_DIR)
    write_sibling_fixture(FIXTURE_PATH, FIXTURE_IDS)


if __name__ == "__main__":
    main()
