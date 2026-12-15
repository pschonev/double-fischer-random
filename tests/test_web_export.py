from pathlib import Path

import chess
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
from dfrc_analysis.positions.siblings import OPERATION_CODES, sibling_group_of
from dfrc_analysis.sharpness.playability import quadratic_balance
from dfrc_analysis.web.export import (
    ExportMeta,
    PositionTable,
    SiblingFixture,
    build_meta,
    build_rows,
    export,
    load_results,
    sibling_fixture,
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


def table_of(root: Path) -> PositionTable:
    return build_rows(load_results(root))


def test_one_row_per_id_sorted_with_all_results_counted(tmp_path: Path) -> None:
    write(tmp_path, "a", 518)
    write(tmp_path, "b", 518)
    write(tmp_path, "a", 498255)
    write(tmp_path, "a", 534)

    table = table_of(tmp_path)
    assert table.dfrc_id == [518, 534, 498255]
    assert table.n_results == [2, 1, 1]
    lengths = {len(getattr(table, name)) for name in table.__struct_fields__}
    assert lengths == {3}


def test_larger_config_wins_then_newest_timestamp(tmp_path: Path) -> None:
    write(tmp_path, "xs-new", 518, "XS", NEW)
    write(tmp_path, "s2-old", 518, "S2", OLD)
    write(tmp_path, "tie-old", 534, "S", OLD)
    write(tmp_path, "tie-new", 534, "S", NEW)
    write(tmp_path, "no-meta", 498255, "S", None)
    write(tmp_path, "with-meta", 498255, "S", OLD)

    table = table_of(tmp_path)
    assert (table.config[0], table.run[0]) == ("S2", "s2-old")
    assert table.analysed_at[0] == OLD
    assert table.run[1] == "tie-new"
    assert table.run[2] == "with-meta"
    assert table.engine[2] == "sf"


def test_symmetry_group_and_operation_columns(tmp_path: Path) -> None:
    for dfrc_id in (518, 534, 498255):
        write(tmp_path, "a", dfrc_id)

    table = table_of(tmp_path)
    assert table.symmetry == ["mirrored", "mirrored", "flipped"]
    assert (table.group_id[0], table.op_code[0]) == (518, "---")
    assert table.group_id == [518, 518, 518]
    assert table.op_code == ["---", "-WB", "--B"]
    assert len(sibling_group_of(498255).members) == 4


def test_fen_parses_as_chess960_with_castling_rights(tmp_path: Path) -> None:
    write(tmp_path, "a", 518)
    write(tmp_path, "a", 498255)

    table = table_of(tmp_path)
    assert table.fen[0].startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq")
    for fen in table.fen:
        board = chess.Board(fen, chess960=True)
        assert board.is_valid()
        assert board.has_castling_rights(chess.WHITE)
        assert board.has_castling_rights(chess.BLACK)
    assert table.white[0] == table.black[0] == "rnbqkbnr"


def test_expanded_tree_has_sharpness_and_playability(tmp_path: Path) -> None:
    write(tmp_path, "a", 518)

    table = table_of(tmp_path)
    assert (table.root_cp[0], table.root_mate[0]) == (20, None)
    assert table.balance[0] is not None
    assert table.sharp_white[0] is not None
    assert table.sharp_black[0] is not None
    assert table.sharp_total[0] is not None
    assert table.playability[0] is not None
    assert 0.0 <= table.playability[0] <= 1.0


def test_root_only_tree_has_balance_but_no_sharpness(tmp_path: Path) -> None:
    write(tmp_path, "a", 40279, tree=node("root", 20))

    table = table_of(tmp_path)
    assert table.balance[0] is not None
    assert 0.0 < table.balance[0] < 1.0
    assert table.sharp_white[0] is None
    assert table.sharp_black[0] is None
    assert table.sharp_total[0] is None
    assert table.playability[0] == 0.0


def test_empty_directory_gives_valid_empty_files(tmp_path: Path) -> None:
    analysis_dir, out_dir = tmp_path / "analysis", tmp_path / "out"
    analysis_dir.mkdir()

    meta = export(analysis_dir, out_dir)
    assert meta.n_positions == 0
    table = msgspec.json.decode(
        (out_dir / "positions.json").read_bytes(), type=PositionTable
    )
    assert table.dfrc_id == []
    assert table.fen == []
    decoded = msgspec.json.decode((out_dir / "meta.json").read_bytes(), type=ExportMeta)
    assert decoded.n_positions == 0
    assert decoded.configs == {}
    assert decoded.symmetry == {"mirrored": 0, "flipped": 0, "asymmetric": 0}


def test_export_writes_counts_and_score_definition(tmp_path: Path) -> None:
    analysis_dir, out_dir = tmp_path / "analysis", tmp_path / "out"
    write(analysis_dir, "a", 518, "S2")
    write(analysis_dir, "a", 498255, "XS")
    write(analysis_dir, "a", 40279, "XS")

    export(analysis_dir, out_dir)
    table = msgspec.json.decode(
        (out_dir / "positions.json").read_bytes(), type=PositionTable
    )
    meta = msgspec.json.decode((out_dir / "meta.json").read_bytes(), type=ExportMeta)
    assert table.dfrc_id == [518, 40279, 498255]
    assert meta == build_meta(table, meta.generated_at)
    assert meta.n_positions == 3
    assert meta.configs == {"S2": 1, "XS": 2}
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


def test_balance_is_quadratic_in_the_root_eval() -> None:
    assert quadratic_balance(0, None, 50) == 1.0
    assert quadratic_balance(25, None, 50) == pytest.approx(0.75)
    assert quadratic_balance(-25, None, 50) == pytest.approx(0.75)
    assert quadratic_balance(50, None, 50) == 0.0
    assert quadratic_balance(400, None, 50) == 0.0
    assert quadratic_balance(None, 3, 50) == 0.0
    assert quadratic_balance(None, None, 50) is None
