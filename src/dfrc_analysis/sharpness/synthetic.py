import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import count
from types import MappingProxyType
from typing import Literal

from dfrc_analysis.analysis.config import AnalysisConfig
from dfrc_analysis.sharpness.tree import Node, Tree, cp_white, mover_cp, walk

Move = tuple[float, int | None]
NodePath = tuple[int, ...]
ChildrenFn = Callable[[int, int, NodePath], Sequence[Move]]
LegalChildrenFn = Callable[[int, int, NodePath, int | None], Sequence[Move]]
PopulationFn = Callable[[random.Random], tuple[float, Tree]]
Losses = Sequence[float]
PopulationKind = Literal["gap", "count", "mixed"]

MIN_MEAN_GAP = 3.0
MAX_MEAN_GAP = 60.0
PLAYABLE_LOSS_MAX = 25.0
MISTAKE_LOSS_RANGE = (100.0, 180.0)
BLUNDER_LOSS_RANGE = (300.0, 500.0)
FORCED_SHARE = 0.2
BLUNDER_SHARE = 0.15
PROMOTED_LOSS = 5.0
REAL_MISTAKE_LOSS = 100.0


def synthetic_config(moves_per_ply: Sequence[int]) -> AnalysisConfig:
    """Config matching a synthetic tree's shape."""
    plies = len(moves_per_ply)
    return AnalysisConfig(
        stockfish_version="synthetic",
        analysis_depth_ply=plies,
        stockfish_depth_per_ply=[1] * plies,
        num_top_moves_per_ply=list(moves_per_ply),
        root_threshold=50,
        prune_threshold=50,
    )


def build_tree(
    root_cp: int,
    moves_per_ply: Sequence[int],
    children: ChildrenFn,
    root_legal_moves: int | None = None,
) -> Tree:
    """Build a tree; `children(depth, parent_cp, path)` lists (mover loss, legal moves of the child)."""
    return _build_tree(
        root_cp,
        moves_per_ply,
        lambda depth, cp, path, _legal: children(depth, cp, path),
        root_legal_moves,
    )


def loss_tree(
    root_cp: int,
    losses_per_ply: Sequence[Losses],
    legal_moves: int | None = None,
) -> Tree:
    """Uniform tree: every node at depth i has children losing `losses_per_ply[i]` for the mover."""
    return build_tree(
        root_cp,
        [len(losses) for losses in losses_per_ply],
        lambda depth, _cp, _path: [
            (loss, legal_moves) for loss in losses_per_ply[depth]
        ],
        root_legal_moves=legal_moves,
    )


def _build_tree(
    root_cp: int,
    moves_per_ply: Sequence[int],
    children: LegalChildrenFn,
    root_legal_moves: int | None,
) -> Tree:
    plies = len(moves_per_ply)
    root = _build_node(root_cp, 0, plies, count(), root_legal_moves, (), children)
    return Tree(
        key="synthetic",
        white_id=0,
        black_id=0,
        white="w",
        black="b",
        cfg=synthetic_config(moves_per_ply),
        moves_known=True,
        root=root,
    )


def _build_node(
    cp: int,
    depth: int,
    plies: int,
    ids: Iterator[int],
    legal_moves: int | None,
    path: NodePath,
    children: LegalChildrenFn,
) -> Node:
    node_id = next(ids)
    kids: tuple[Node, ...] = ()
    if depth < plies:
        sign = 1 if depth % 2 == 0 else -1
        moves = children(depth, cp, path, legal_moves)
        kids = tuple(
            _build_node(
                round(cp - sign * loss),
                depth + 1,
                plies,
                ids,
                child_legal,
                (*path, index),
                children,
            )
            for index, (loss, child_legal) in enumerate(moves)
        )
    return Node(node_id, depth, "x", None, None, legal_moves, cp, None, kids)


def shift_node(node: Node, offset_cp: int) -> Node:
    """Add `offset_cp` to the eval of `node` and all its descendants."""
    cp = None if node.eval_cp is None else node.eval_cp + offset_cp
    kids = tuple(shift_node(child, offset_cp) for child in node.children)
    return replace(node, eval_cp=cp, children=kids)


def shift(tree: Tree, offset_cp: int) -> Tree:
    """Add `offset_cp` to every eval in the tree."""
    return replace(tree, root=shift_node(tree.root, offset_cp))


def perturb(tree: Tree, rng: random.Random, sigma: float) -> Tree:
    """Add Gaussian noise (rounded to int) to every non-root eval."""
    return replace(tree, root=_perturbed(tree.root, rng, sigma, is_root=True))


def _perturbed(node: Node, rng: random.Random, sigma: float, *, is_root: bool) -> Node:
    cp = node.eval_cp
    if cp is not None and not is_root:
        cp = round(cp + rng.gauss(0, sigma))
    kids = tuple(
        _perturbed(child, rng, sigma, is_root=False) for child in node.children
    )
    return replace(node, eval_cp=cp, children=kids)


def mirror_spec(spec: Sequence[Losses]) -> tuple[Losses, ...]:
    """Swap White and Black plies: (a, b, c, d) becomes (b, a, d, c)."""
    if len(spec) % 2:
        raise ValueError("spec needs an even number of plies")
    swapped = [ply for pair in zip(spec[1::2], spec[0::2], strict=True) for ply in pair]
    return tuple(swapped)


def _real_mistakes(node: Node, min_loss: float) -> list[Node]:
    known = [child for child in node.children if cp_white(child) is not None]
    if not known:
        return []
    best = max(mover_cp(node, child) for child in known)
    return [child for child in known if best - mover_cp(node, child) >= min_loss]


def _replace_child(node: Node, child_id: int, new_child: Node) -> Node:
    kids = tuple(
        new_child
        if child.id == child_id
        else _replace_child(child, child_id, new_child)
        for child in node.children
    )
    return replace(node, children=kids)


@dataclass(frozen=True)
class Promotion:
    """An edited tree and the id of the node whose alternative was promoted."""

    tree: Tree
    node_id: int


def promote_alternative(
    tree: Tree,
    rng: random.Random,
    loss: float = PROMOTED_LOSS,
    min_loss: float = REAL_MISTAKE_LOSS,
) -> Promotion | None:
    """Turn one real mistake at a random node into a playable move; None if there is none."""
    nodes = [node for node in walk(tree.root) if _real_mistakes(node, min_loss)]
    if not nodes:
        return None
    node = rng.choice(nodes)
    child = rng.choice(_real_mistakes(node, min_loss))
    best = max(mover_cp(node, sibling) for sibling in node.children)
    target = best - loss
    white_target = target if node.white_to_move else -target
    moved = shift_node(child, round(white_target) - child.eval_cp)
    edited = replace(tree, root=_replace_child(tree.root, child.id, moved))
    return Promotion(edited, node.id)


def _cumulative_gaps(rng: random.Random, mean_gap: float, moves: int) -> list[float]:
    losses = [0.0]
    for _ in range(moves - 1):
        losses.append(losses[-1] + rng.expovariate(1 / mean_gap))
    return losses


def _forced_flag(rng: random.Random) -> int | None:
    return 1 if rng.random() < FORCED_SHARE else None


def gap_tree(rng: random.Random, moves: int = 5, plies: int = 3) -> tuple[float, Tree]:
    """Alternatives lose cumulative exponential gaps; difficulty is the hidden mean gap."""
    mean_gap = rng.uniform(MIN_MEAN_GAP, MAX_MEAN_GAP)

    def children(_depth: int, _cp: int, _path: NodePath) -> list[Move]:
        return [(loss, None) for loss in _cumulative_gaps(rng, mean_gap, moves)]

    return mean_gap, build_tree(0, [moves] * plies, children)


def count_tree(
    rng: random.Random,
    moves: int = 5,
    plies: int = 3,
) -> tuple[float, Tree]:
    """Each alternative is playable with hidden probability p; difficulty is 1 - p."""
    playable_share = rng.random()

    def children(_depth: int, _cp: int, _path: NodePath) -> list[Move]:
        losses = [0.0]
        for _ in range(moves - 1):
            if rng.random() < playable_share:
                losses.append(rng.uniform(0.0, PLAYABLE_LOSS_MAX))
            else:
                losses.append(rng.uniform(*MISTAKE_LOSS_RANGE))
        return [(loss, None) for loss in losses]

    return 1.0 - playable_share, build_tree(0, [moves] * plies, children)


def mixed_tree(
    rng: random.Random,
    moves: int = 5,
    plies: int = 3,
) -> tuple[float, Tree]:
    """Gap tree with forced nodes and occasional huge blunders among the alternatives."""
    mean_gap = rng.uniform(MIN_MEAN_GAP, MAX_MEAN_GAP)

    def children(
        _depth: int,
        _cp: int,
        _path: NodePath,
        legal: int | None,
    ) -> list[Move]:
        if legal == 1:
            return [(0.0, _forced_flag(rng))]
        losses = _cumulative_gaps(rng, mean_gap, moves)
        alternatives = [
            rng.uniform(*BLUNDER_LOSS_RANGE) if rng.random() < BLUNDER_SHARE else loss
            for loss in losses[1:]
        ]
        return [(loss, _forced_flag(rng)) for loss in [0.0, *alternatives]]

    tree = _build_tree(0, [moves] * plies, children, _forced_flag(rng))
    return mean_gap, tree


GENERATORS: Mapping[PopulationKind, PopulationFn] = MappingProxyType(
    {"gap": gap_tree, "count": count_tree, "mixed": mixed_tree},
)


def population(
    generator: PopulationFn,
    rng: random.Random,
    size: int,
) -> tuple[tuple[float, Tree], ...]:
    """Draw `size` (hidden difficulty, tree) pairs."""
    return tuple(generator(rng) for _ in range(size))
