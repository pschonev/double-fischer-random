import asyncio
from pathlib import Path

import chess
import msgspec
from legacy_data import LEGACY_FILE_1000
from rule_evaluator import RuleEvaluator

from dfrc_analysis.analysis.analyzer import analyse_boards, subtree_nodes
from dfrc_analysis.analysis.config import AnalysisConfig, load_config
from dfrc_analysis.analysis.engine import Evaluator, pool_of
from dfrc_analysis.analysis.results import (
    AnalysisData,
    AnalysisMeta,
    AnalysisParams,
    PositionAnalysis,
    PositionNode,
)
from dfrc_analysis.positions.positions import build_dfrc_board
from dfrc_analysis.utils import calculate_subtree_size
from dfrc_analysis.web.loader import load_tree

WHITE_ID = 100
BLACK_ID = 200
NEVER = 10_000
FOOLS_MATE_MOVE = "d8h4"
BEFORE_FOOLS_MATE = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2"
MATED = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
STALEMATED = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
KNIGHT_SHUFFLE = frozenset({"g1f3", "f3g1", "g8f6", "f6g8"})
KNIGHT_DEVELOPMENT = frozenset({"g1f3", "b1c3", "g8f6", "b8c6"})


def make_config(
    depths: list[int],
    widths: list[int],
    root_threshold: int = NEVER,
    prune_threshold: int = NEVER,
) -> AnalysisConfig:
    return AnalysisConfig(
        stockfish_version="test",
        analysis_depth_ply=len(widths),
        stockfish_depth_per_ply=depths,
        num_top_moves_per_ply=widths,
        root_threshold=root_threshold,
        prune_threshold=prune_threshold,
    )


def analyse(
    evaluator: Evaluator,
    cfg: AnalysisConfig,
    boards: list[chess.Board],
) -> tuple[list[PositionNode], int]:
    """Run the analyzer core; return the trees and the summed progress."""
    progress: list[int] = []
    trees = asyncio.run(analyse_boards(evaluator, cfg, boards, progress.append))
    return trees, sum(progress)


def dfrc_board() -> chess.Board:
    return build_dfrc_board(WHITE_ID, BLACK_ID)


def nodes(node: PositionNode) -> list[PositionNode]:
    return [node, *(n for child in node.children for n in nodes(child))]


def nodes_by_ply(root: PositionNode) -> list[int]:
    counts = []
    level = [root]
    while level:
        counts.append(len(level))
        level = [child for node in level for child in node.children]
    return counts


def assert_replayable(node: PositionNode, board: chess.Board) -> None:
    """Every child move must be legal on the board reached by this path."""
    for child in node.children:
        after = board.copy(stack=False)
        after.push(after.parse_uci(child.move))
        assert_replayable(child, after)


def test_tree_shape_and_node_count() -> None:
    evaluator = RuleEvaluator()
    cfg = make_config([11, 12, 13], [3, 2, 2])
    (tree,), progress = analyse(evaluator, cfg, [dfrc_board()])

    assert nodes_by_ply(tree) == [1, 3, 6, 12]
    assert all(not n.children for n in nodes(tree) if n.analysis.pv is None)
    assert len(nodes(tree)) == calculate_subtree_size(0, 3, (3, 2, 2))
    assert {(depth, width) for _, depth, width in evaluator.calls} == {
        (11, 3),
        (12, 2),
        (13, 2),
    }
    assert progress == subtree_nodes(cfg, 0)
    assert_replayable(tree, dfrc_board())


def test_leaves_are_unsearched_and_inner_nodes_searched() -> None:
    cfg = make_config([5, 5], [2, 2])
    (tree,), _ = analyse(RuleEvaluator(), cfg, [dfrc_board()])

    for node in nodes(tree):
        if node.children:
            assert node.analysis.pv
        else:
            assert node.analysis == PositionAnalysis(cpl=None, mate=None, pv=None)


def test_parent_eval_is_the_parents_multipv_eval() -> None:
    evaluator = RuleEvaluator()
    cfg = make_config([5, 6, 7], [3, 3, 3])
    (tree,), _ = analyse(evaluator, cfg, [dfrc_board()])

    assert tree.parent_eval is None

    def check(node: PositionNode, board: chess.Board, ply: int) -> None:
        if not node.children:
            return
        candidates = asyncio.run(
            evaluator.analyse(
                board,
                cfg.stockfish_depth_per_ply[ply],
                cfg.num_top_moves_per_ply[ply],
            ),
        )
        assert [c.move for c in candidates] == [child.move for child in node.children]
        for candidate, child in zip(candidates, node.children, strict=True):
            assert child.parent_eval == PositionAnalysis(
                cpl=candidate.cp,
                mate=candidate.mate,
                pv=None,
            )
            after = board.copy(stack=False)
            after.push(after.parse_uci(child.move))
            check(child, after, ply + 1)

    check(tree, dfrc_board(), 0)


def test_transposed_paths_keep_their_own_move_and_parent_eval() -> None:
    evaluator = RuleEvaluator(preferred=KNIGHT_DEVELOPMENT)
    cfg = make_config([1, 2, 3, 4, 5], [2] * 5)
    (tree,), progress = analyse(evaluator, cfg, [chess.Board()])

    internal = sum(1 for n in nodes(tree) if n.analysis.pv)
    assert internal == 31
    assert len(evaluator.calls) < internal
    assert_replayable(tree, chess.Board())
    assert progress == subtree_nodes(cfg, 0)

    by_position: dict[str, list[PositionNode]] = {}

    def collect(node: PositionNode, board: chess.Board) -> None:
        if node.analysis.pv:
            by_position.setdefault(board.epd() + str(len(board.move_stack)), []).append(
                node,
            )
        for child in node.children:
            after = board.copy()
            after.push(after.parse_uci(child.move))
            collect(child, after)

    collect(tree, chess.Board())
    shared = [group for group in by_position.values() if len(group) > 1]
    assert shared
    for group in shared:
        assert len({n.analysis.cpl for n in group}) == 1
    assert any(len({n.move for n in group}) > 1 for group in shared)


def test_position_revisited_at_another_ply_is_searched_at_that_ply() -> None:
    evaluator = RuleEvaluator(preferred=KNIGHT_SHUFFLE)
    cfg = make_config([10, 11, 12, 13, 14], [1] * 5)
    (tree,), progress = analyse(evaluator, cfg, [chess.Board()])

    chain = nodes(tree)
    assert [n.move for n in chain] == ["root", "g1f3", "g8f6", "f3g1", "f6g8", "g1f3"]
    assert nodes_by_ply(tree) == [1] * 6
    assert chain[-1].children == []
    assert [depth for _, depth, _ in evaluator.calls] == [10, 11, 12, 13, 14]
    assert evaluator.calls[0][0] == evaluator.calls[4][0]
    assert progress == subtree_nodes(cfg, 0)


def test_prune_threshold_applies_to_inner_nodes_not_the_root() -> None:
    cfg = make_config([5, 5, 5], [3, 3, 3], root_threshold=NEVER, prune_threshold=150)
    evaluator = RuleEvaluator(spread=0, offset=200)
    (tree,), progress = analyse(evaluator, cfg, [dfrc_board()])

    assert len(tree.children) == 3
    for child in tree.children:
        assert child.children == []
        assert child.analysis.cpl == 200
    assert len(evaluator.calls) == 1 + 3
    assert progress == subtree_nodes(cfg, 0)


def test_root_threshold_stops_expansion_at_the_root() -> None:
    cfg = make_config([5, 5], [3, 3], root_threshold=150)
    evaluator = RuleEvaluator(spread=0, offset=-200)
    (tree,), progress = analyse(evaluator, cfg, [dfrc_board()])

    assert tree.children == []
    assert tree.analysis.cpl == -200
    assert len(evaluator.calls) == 1
    assert progress == subtree_nodes(cfg, 0)


def test_mate_score_stops_expansion() -> None:
    cfg = make_config([5, 5], [3, 3])
    (tree,), _ = analyse(RuleEvaluator(mate=3), cfg, [dfrc_board()])

    assert tree.children == []
    assert tree.analysis.mate == 3


def test_checkmate_child_is_kept_without_calling_the_engine() -> None:
    evaluator = RuleEvaluator(preferred=frozenset({FOOLS_MATE_MOVE}))
    cfg = make_config([5, 5], [2, 2])
    start = chess.Board(BEFORE_FOOLS_MATE)
    (tree,), progress = analyse(evaluator, cfg, [start])

    mate_node = tree.children[0]
    assert mate_node.move == FOOLS_MATE_MOVE
    assert mate_node.terminal == "checkmate"
    assert mate_node.children == []
    assert mate_node.parent_eval is not None
    mated_epd = chess.Board(MATED).epd()
    assert mated_epd not in [epd for epd, _, _ in evaluator.calls]
    assert progress == subtree_nodes(cfg, 0)


def test_terminal_roots_are_kept_with_a_marker() -> None:
    evaluator = RuleEvaluator()
    cfg = make_config([5, 5], [2, 2])
    boards = [chess.Board(MATED), chess.Board(STALEMATED)]
    trees, progress = analyse(evaluator, cfg, boards)

    assert [t.terminal for t in trees] == ["checkmate", "stalemate"]
    assert all(t.children == [] and t.parent_eval is None for t in trees)
    assert evaluator.calls == []
    assert progress == 2 * subtree_nodes(cfg, 0)


def test_batch_and_single_modes_build_identical_trees() -> None:
    boards = [build_dfrc_board(w, b) for w, b in [(1, 2), (300, 400), (959, 0)]]
    cfg = make_config([5, 6, 7], [3, 2, 2], root_threshold=NEVER, prune_threshold=60)

    single_trees, _ = analyse(RuleEvaluator(seed=7), cfg, boards)
    pool = pool_of([RuleEvaluator(seed=7) for _ in range(3)])
    batch_trees, _ = analyse(pool, cfg, boards)

    assert batch_trees == single_trees
    assert any(len(nodes(t)) > 1 for t in single_trees)


def make_data(tree: PositionNode, cfg: AnalysisConfig) -> AnalysisData:
    params = AnalysisParams(WHITE_ID, BLACK_ID, threads=1, hash=16, cfg_id="XS")
    meta = AnalysisMeta(
        engine="rule-evaluator",
        config=cfg,
        mode="batch",
        timestamp="2026-01-01T00:00:00+00:00",
    )
    return AnalysisData(params, "test", tree, meta)


def test_castling_moves_reach_the_tree() -> None:
    """A position where castling is possible after one quiet move must offer it to the engine."""
    board = build_dfrc_board(WHITE_ID, BLACK_ID)
    for square in chess.SquareSet(chess.BB_RANK_1 | chess.BB_RANK_8):
        piece = board.piece_at(square)
        if piece and piece.piece_type not in (chess.KING, chess.ROOK):
            board.remove_piece_at(square)
    cfg = make_config([1, 1], [NEVER, NEVER])
    (root,), _ = analyse(RuleEvaluator(), cfg, [board])
    castles = [
        child.move
        for child in root.children
        if board.is_castling(chess.Move.from_uci(child.move))
    ]
    assert len(castles) == 2


def test_round_trip_and_loader_use_parent_eval(tmp_path: Path) -> None:
    cfg = load_config("XS")
    (tree,), _ = analyse(RuleEvaluator(spread=40), cfg, [dfrc_board()])
    data = make_data(tree, cfg)

    decoded = msgspec.json.decode(msgspec.json.encode(data), type=AnalysisData)
    assert decoded == data
    assert decoded.meta is not None
    assert decoded.meta.config == cfg

    path = tmp_path / "1.json"
    path.write_bytes(msgspec.json.encode(data))
    loaded = load_tree(path)

    assert loaded.moves_known
    assert loaded.root.eval_cp == tree.analysis.cpl
    parent_evals = [c.parent_eval for c in tree.children]
    assert None not in parent_evals
    assert [c.eval_cp for c in loaded.root.children] == [
        e.cpl for e in parent_evals if e is not None
    ]
    assert any(
        c.eval_cp != src.analysis.cpl
        for c, src in zip(loaded.root.children, tree.children, strict=True)
    )


def test_legacy_files_still_load(tmp_path: Path) -> None:
    legacy = (
        '{"params": {"white_id": 0, "black_id": 0, "threads": 1, "hash": 16,'
        ' "cfg_id": "XS"}, "analyzer": "old", "analysis_tree": {"move": "root",'
        ' "children": [{"move": "zz", "children": [], "analysis":'
        ' {"cpl": 7, "mate": null, "pv": null}}], "analysis":'
        ' {"cpl": 0, "mate": null, "pv": ["e2e4"]}}}'
    )
    path = tmp_path / "legacy.json"
    path.write_text(legacy)

    data = msgspec.json.decode(legacy, type=AnalysisData)
    assert data.meta is None
    assert data.analysis_tree.parent_eval is None
    assert data.analysis_tree.terminal is None

    loaded = load_tree(path)
    assert not loaded.moves_known
    assert loaded.root.children[0].eval_cp == 7


def test_repository_legacy_file_decodes() -> None:
    data = msgspec.json.decode(
        LEGACY_FILE_1000.read_bytes(),
        type=AnalysisData,
    )
    assert data.meta is None
    assert data.analysis_tree.analysis.cpl == -57
