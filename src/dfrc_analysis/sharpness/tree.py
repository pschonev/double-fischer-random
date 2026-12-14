import math
from collections.abc import Iterator
from dataclasses import dataclass, replace

from dfrc_analysis.analysis.config import AnalysisConfig

MATE_CP = 10_000


@dataclass(frozen=True)
class Node:
    """Position after `depth` plies; san/fen/legal_moves are None where unknown."""

    id: int
    depth: int
    label: str
    san: str | None
    fen: str | None
    legal_moves: int | None
    eval_cp: int | None
    mate: int | None
    children: tuple["Node", ...]

    @property
    def white_to_move(self) -> bool:
        return self.depth % 2 == 0


@dataclass(frozen=True)
class Tree:
    """Analysis tree of one DFRC position; moves_known is False for legacy files."""

    key: str
    white_id: int
    black_id: int
    white: str
    black: str
    cfg: AnalysisConfig
    moves_known: bool
    root: Node


def walk(node: Node) -> Iterator[Node]:
    """Yield nodes in pre-order."""
    yield node
    for child in node.children:
        yield from walk(child)


def cp_white(node: Node) -> int | None:
    """White-POV eval with mate as +-MATE_CP; None if unknown."""
    if node.mate is not None:
        return MATE_CP if node.mate > 0 else -MATE_CP
    return node.eval_cp


def engine_calls(tree: Tree) -> int:
    """Number of multipv engine calls: one per node that has children."""
    return sum(1 for node in walk(tree.root) if node.children)


def truncate(tree: Tree, k: int, d: int) -> Tree:
    """Keep the k best replies per node (mover's view) and drop nodes deeper than d."""
    if k < 1 or d < 1:
        raise ValueError("k and d must be at least 1")
    return replace(
        tree,
        cfg=_resized_config(tree.cfg, k, d),
        root=_truncated(tree.root, k, d),
    )


def mover_cp(parent: Node, child: Node) -> float:
    """Eval of `child` from the point of view of the side moving at `parent`."""
    cp = cp_white(child)
    if cp is None:
        return -math.inf
    return cp if parent.white_to_move else -cp


def _truncated(node: Node, k: int, d: int) -> Node:
    if node.depth >= d:
        return replace(node, children=())
    ranked = sorted(
        node.children,
        key=lambda child: mover_cp(node, child),
        reverse=True,
    )
    return replace(
        node,
        children=tuple(_truncated(child, k, d) for child in ranked[:k]),
    )


def _resized_config(cfg: AnalysisConfig, k: int, d: int) -> AnalysisConfig:
    depths = cfg.stockfish_depth_per_ply
    return AnalysisConfig(
        stockfish_version=cfg.stockfish_version,
        analysis_depth_ply=d,
        stockfish_depth_per_ply=[depths[min(ply, len(depths) - 1)] for ply in range(d)],
        num_top_moves_per_ply=[k] * d,
        root_threshold=cfg.root_threshold,
        prune_threshold=cfg.prune_threshold,
    )
