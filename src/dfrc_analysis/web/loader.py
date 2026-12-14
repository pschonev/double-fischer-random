import logging
from collections.abc import Iterator
from itertools import count
from pathlib import Path

import chess
import msgspec

from dfrc_analysis.analysis.config import load_config
from dfrc_analysis.analysis.results import AnalysisData, PositionNode, sibling_eval
from dfrc_analysis.positions.positions import build_dfrc_board, get_chess960_position
from dfrc_analysis.sharpness.tree import Node, Tree

logger = logging.getLogger(__name__)

KEY_SEPARATOR = ":"  # keys are URL path segments, so no "/"


def tree_paths(analysis_dir: Path) -> dict[str, Path]:
    """Analysis files by key: "<stem>" for flat files, "<run>:<stem>" for `<run>/<stem>.json`."""
    flat = {path.stem: path for path in sorted(analysis_dir.glob("*.json"))}
    nested = {
        f"{path.parent.name}{KEY_SEPARATOR}{path.stem}": path
        for path in sorted(analysis_dir.glob("*/*.json"))
    }
    return flat | nested


def load_trees(analysis_dir: Path) -> dict[str, Tree]:
    """Load every analysis JSON in `analysis_dir` and its run subdirectories."""
    trees = {
        key: load_tree(path, key) for key, path in tree_paths(analysis_dir).items()
    }
    legacy = sum(not tree.moves_known for tree in trees.values())
    logger.info("Loaded %d analysis files (%d legacy)", len(trees), legacy)
    return trees


def load_tree(path: Path, key: str | None = None) -> Tree:
    """Load one analysis file (key defaults to the stem); raise ValueError on an illegal move in a new-format file."""
    data = msgspec.json.decode(path.read_bytes(), type=AnalysisData)
    params = data.params
    board = build_dfrc_board(params.white_id, params.black_id)
    root = data.analysis_tree
    moves_known = all(_is_legal(board, child.move) for child in root.children)
    ids = count()
    root_id = next(ids)
    if moves_known:
        children = tuple(
            _replayed_node(c, 1, board, ids, path.name) for c in root.children
        )
    else:
        children = tuple(_legacy_node(c, 1, ids) for c in root.children)
    return Tree(
        key=path.stem if key is None else key,
        white_id=params.white_id,
        black_id=params.black_id,
        white=get_chess960_position(params.white_id),
        black=get_chess960_position(params.black_id),
        cfg=load_config(params.cfg_id),
        moves_known=moves_known,
        root=_node(root, root_id, 0, None, board, children),
    )


def _is_legal(board: chess.Board, uci: str) -> bool:
    try:
        board.parse_uci(uci)
    except ValueError:
        return False
    return True


def _node(
    src: PositionNode,
    node_id: int,
    depth: int,
    san: str | None,
    board: chess.Board | None,
    children: tuple[Node, ...],
) -> Node:
    evaluation = sibling_eval(src)
    return Node(
        id=node_id,
        depth=depth,
        label=src.move,
        san=san,
        fen=None if board is None else board.fen(),
        legal_moves=None if board is None else board.legal_moves.count(),
        eval_cp=evaluation.cpl,
        mate=evaluation.mate,
        children=children,
    )


def _legacy_node(src: PositionNode, depth: int, ids: Iterator[int]) -> Node:
    node_id = next(ids)
    children = tuple(_legacy_node(child, depth + 1, ids) for child in src.children)
    return _node(src, node_id, depth, None, None, children)


def _replayed_node(
    src: PositionNode,
    depth: int,
    parent: chess.Board,
    ids: Iterator[int],
    file_name: str,
) -> Node:
    try:
        move = parent.parse_uci(src.move)
    except ValueError as e:
        played = " ".join(m.uci() for m in parent.move_stack)
        raise ValueError(
            f"{file_name}: illegal move {src.move!r} at depth {depth} after [{played}]",
        ) from e
    san = parent.san(move)
    board = parent.copy()
    board.push(move)
    node_id = next(ids)
    children = tuple(
        _replayed_node(c, depth + 1, board, ids, file_name) for c in src.children
    )
    return _node(src, node_id, depth, san, board, children)
