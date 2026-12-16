from pathlib import Path

import msgspec
import pytest

from dfrc_analysis.analysis.config import AnalysisConfig
from dfrc_analysis.analysis.results import (
    AnalysisData,
    AnalysisMeta,
    AnalysisParams,
    PositionAnalysis,
    PositionNode,
)
from dfrc_analysis.positions.positions import build_dfrc_board, dfrc_to_chess960_uids
from dfrc_analysis.positions.siblings import OPERATION_CODES
from dfrc_analysis.sharpness.playability import quadratic_balance
from dfrc_analysis.sharpness.registry import find_variant
from dfrc_analysis.web.export import (
    FIRST_PAGE_SIZE,
    ExportMeta,
    PositionTable,
    RunInfo,
    ScoreFixture,
    SiblingFixture,
    build_meta,
    build_table,
    export,
    load_results,
    row_scores,
    score_definition,
    score_fixture,
    sibling_fixture,
    write_score_fixture,
    write_sibling_fixture,
)

NEVER = 10_000
OLD = "2026-12-14T00:00:00+00:00"
NEW = "2026-12-15T00:00:00+00:00"
CONFIG = AnalysisConfig(
    stockfish_version="test",
    analysis_depth_ply=2,
    stockfish_depth_per_ply=[5, 5],
    num_top_moves_per_ply=[2, 2],
    root_threshold=NEVER,
    prune_threshold=NEVER,
)
COLUMNS = {"id", "cp", "mate", "sw", "sb", "run"}


def node(
    move: str, cpl: int, children: list[PositionNode] | None = None
) -> PositionNode:
    return PositionNode(
        move, children or [], PositionAnalysis(cpl=cpl, mate=None, pv=None)
    )


def expanded_tree(dfrc_id: int) -> PositionNode:
    """Root with two replies, each followed by one reply, all legal in the position."""
    white, black = dfrc_to_chess960_uids(dfrc_id)
    board = build_dfrc_board(white, black)
    children = []
    for cpl, first in zip((10, 25), list(board.legal_moves)[:2], strict=True):
        after = board.copy()
        after.push(first)
        reply = next(iter(after.legal_moves))
        children.append(node(first.uci(), cpl, [node(reply.uci(), cpl)]))
    return node("root", 20, children)


def write(
    root: Path,
    run: str,
    dfrc_id: int,
    cfg_id: str = "XS",
    timestamp: str | None = OLD,
    tree: PositionNode | None = None,
) -> None:
    white, black = dfrc_to_chess960_uids(dfrc_id)
    params = AnalysisParams(white, black, threads=1, hash=16, cfg_id=cfg_id)
    meta = None if timestamp is None else AnalysisMeta("sf", CONFIG, "batch", timestamp)
    data = AnalysisData(params, "test", tree or expanded_tree(dfrc_id), meta)
    path = root / run / f"{dfrc_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(msgspec.json.encode(data))


def table_of(root: Path) -> tuple[PositionTable, list[RunInfo]]:
    return build_table(load_results(root))


def test_one_row_per_id_sorted_with_equal_length_columns(tmp_path: Path) -> None:
    write(tmp_path, "a", 518)
    write(tmp_path, "b", 518)
    write(tmp_path, "a", 498255)
    write(tmp_path, "a", 534)

    table, _ = table_of(tmp_path)
    assert table.id == [518, 534, 498255]
    assert {len(getattr(table, name)) for name in table.__struct_fields__} == {3}


def test_larger_config_wins_then_newest_timestamp(tmp_path: Path) -> None:
    write(tmp_path, "xs-new", 518, "XS", NEW)
    write(tmp_path, "s2-old", 518, "S2", OLD)
    write(tmp_path, "tie-old", 534, "S", OLD)
    write(tmp_path, "tie-new", 534, "S", NEW)
    write(tmp_path, "no-meta", 498255, "S", None)
    write(tmp_path, "with-meta", 498255, "S", OLD)

    table, runs = table_of(tmp_path)
    winners = [runs[i] for i in table.run]
    assert [(r.name, r.config) for r in winners] == [
        ("s2-old", "S2"),
        ("tie-new", "S"),
        ("with-meta", "S"),
    ]
    assert winners[0].analysed_to == OLD
    assert winners[2].engine == "sf"


def test_runs_table_matches_run_indices_and_date_ranges(tmp_path: Path) -> None:
    write(tmp_path, "early", 518, "XS", OLD)
    write(tmp_path, "early", 534, "XS", NEW)
    write(tmp_path, "late", 498255, "S", NEW)
    write(tmp_path, "legacy", 40279, "XS", None)

    table, runs = table_of(tmp_path)
    by_id = {i: runs[r] for i, r in zip(table.id, table.run, strict=True)}
    assert by_id[518] == by_id[534]
    assert by_id[518] == RunInfo("early", "XS", "sf", OLD, NEW)
    assert by_id[498255] == RunInfo("late", "S", "sf", NEW, NEW)
    assert by_id[40279] == RunInfo("legacy", "XS", None, None, None)
    assert len(runs) == 3
    assert all(0 <= r < len(runs) for r in table.run)
    assert set(table.run) == set(range(len(runs)))


def test_expanded_tree_stores_rounded_sharpness(tmp_path: Path) -> None:
    write(tmp_path, "a", 518)

    table, _ = table_of(tmp_path)
    (result,) = load_results(tmp_path)
    definition = score_definition()
    sharp = find_variant(definition.variant).compute(result.tree, definition.params)
    assert sharp.white is not None
    assert sharp.black is not None
    assert (table.cp[0], table.mate[0]) == (20, None)
    assert table.sw[0] == round(sharp.white * 100)
    assert table.sb[0] == round(sharp.black * 100)
    for points in (table.sw[0], table.sb[0]):
        assert isinstance(points, int)
        assert 0 <= points <= 100


def test_root_only_tree_has_eval_but_no_sharpness(tmp_path: Path) -> None:
    write(tmp_path, "a", 40279, tree=node("root", 20))

    table, _ = table_of(tmp_path)
    assert table.cp == [20]
    assert table.sw == [None]
    assert table.sb == [None]
    scores = row_scores(table.cp[0], table.mate[0], None, None, score_definition())
    assert scores.balance is not None
    assert 0.0 < scores.balance < 1.0
    assert scores.sharp_total is None
    assert scores.playability == 0.0


def test_row_scores_from_rounded_sharpness() -> None:
    definition = score_definition()
    assert row_scores(0, None, 0, 0, definition).sharp_total == 0.0
    assert row_scores(0, None, 0, 0, definition).playability == 1.0
    assert row_scores(0, None, 100, 0, definition).sharp_total == 1.0
    assert row_scores(0, None, 100, 0, definition).playability == 0.0
    assert row_scores(0, None, 50, 50, definition).sharp_total == pytest.approx(0.5)
    assert row_scores(0, None, 50, None, definition).sharp_total is None
    assert row_scores(None, None, 50, 50, definition).playability is None
    assert row_scores(None, 3, 0, 0, definition).playability == 0.0


def test_first_page_is_the_top_rows_of_the_default_sort(tmp_path: Path) -> None:
    analysis_dir, out_dir = tmp_path / "analysis", tmp_path / "out"
    ids = list(range(200, 200 + FIRST_PAGE_SIZE + 5))
    for dfrc_id in reversed(ids):
        write(analysis_dir, "a", dfrc_id)

    export(analysis_dir, out_dir)
    full = msgspec.json.decode((out_dir / "positions.json").read_bytes(), type=PositionTable)
    first = msgspec.json.decode((out_dir / "first-page.json").read_bytes(), type=PositionTable)
    assert full.id == ids
    assert first.id == ids[:FIRST_PAGE_SIZE]
    for name in full.__struct_fields__:
        assert getattr(first, name) == getattr(full, name)[:FIRST_PAGE_SIZE]


def test_empty_directory_gives_valid_empty_files(tmp_path: Path) -> None:
    analysis_dir, out_dir = tmp_path / "analysis", tmp_path / "out"
    analysis_dir.mkdir()

    meta = export(analysis_dir, out_dir)
    assert meta.n_positions == 0
    for name in ("positions.json", "first-page.json"):
        table = msgspec.json.decode((out_dir / name).read_bytes(), type=PositionTable)
        assert table.id == []
        assert table.run == []
    decoded = msgspec.json.decode((out_dir / "meta.json").read_bytes(), type=ExportMeta)
    assert decoded.n_positions == 0
    assert decoded.configs == {}
    assert decoded.runs == []
    assert decoded.symmetry == {"mirrored": 0, "flipped": 0, "asymmetric": 0}


def test_export_writes_slim_columns_counts_and_score_definition(tmp_path: Path) -> None:
    analysis_dir, out_dir = tmp_path / "analysis", tmp_path / "out"
    write(analysis_dir, "a", 518, "S2")
    write(analysis_dir, "a", 498255, "XS")
    write(analysis_dir, "a", 40279, "XS", tree=node("root", 20))

    export(analysis_dir, out_dir)
    raw = msgspec.json.decode((out_dir / "positions.json").read_bytes())
    assert set(raw) == COLUMNS
    assert raw["id"] == [518, 40279, 498255]
    assert raw["sw"][1] is None
    assert all(isinstance(points, int) for points in (raw["sw"][0], raw["sb"][0]))

    table = msgspec.json.decode((out_dir / "positions.json").read_bytes(), type=PositionTable)
    meta = msgspec.json.decode((out_dir / "meta.json").read_bytes(), type=ExportMeta)
    expected_table, runs = table_of(analysis_dir)
    assert table == expected_table
    assert meta == build_meta(table, runs, meta.generated_at)
    assert meta.n_positions == 3
    assert meta.configs == {"S2": 1, "XS": 2}
    assert [(r.name, r.config) for r in meta.runs] == [("a", "S2"), ("a", "XS")]
    assert meta.symmetry == {"mirrored": 1, "flipped": 1, "asymmetric": 1}
    assert meta.score.variant == "line_traps"
    assert meta.score.params["k"] == 5
    assert meta.score.balance_zero_at == 50


def test_sibling_fixture_lists_members_with_operation_codes(tmp_path: Path) -> None:
    fixtures = sibling_fixture([518, 498255, 1477])
    assert [len(f.members) for f in fixtures] == [4, 4, 8]
    assert fixtures[0].symmetry == "mirrored"
    assert fixtures[0].codes[0] == ("---", 518)
    assert [code for code, _ in fixtures[2].codes] == list(OPERATION_CODES)
    assert fixtures[0].fen == build_dfrc_board(518, 518).fen()

    path = tmp_path / "fixture.json"
    write_sibling_fixture(path, [518, 498255])
    decoded = msgspec.json.decode(path.read_bytes(), type=list[SiblingFixture])
    assert [f.dfrc_id for f in decoded] == [518, 498255]


def test_score_fixture_round_trips_with_known_and_missing_values(tmp_path: Path) -> None:
    path = tmp_path / "scores.json"
    write_score_fixture(path)

    decoded = msgspec.json.decode(path.read_bytes(), type=ScoreFixture)
    assert decoded == score_fixture()
    assert decoded.score == score_definition()
    cases = {(c.cp, c.mate, c.sw, c.sb): c for c in decoded.cases}
    assert cases[(0, None, 0, 0)].playability == 1.0
    assert cases[(0, None, None, None)].playability == 0.0
    assert cases[(None, None, 50, 50)].playability is None
    assert cases[(None, 3, 50, 50)].balance == 0.0


def test_balance_is_quadratic_in_the_root_eval() -> None:
    assert quadratic_balance(0, None, 50) == 1.0
    assert quadratic_balance(25, None, 50) == pytest.approx(0.75)
    assert quadratic_balance(-25, None, 50) == pytest.approx(0.75)
    assert quadratic_balance(50, None, 50) == 0.0
    assert quadratic_balance(400, None, 50) == 0.0
    assert quadratic_balance(None, 3, 50) == 0.0
    assert quadratic_balance(None, None, 50) is None
