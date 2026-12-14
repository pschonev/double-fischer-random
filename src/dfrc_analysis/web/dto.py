from typing import Annotated, Literal

import msgspec

from dfrc_analysis.sharpness.params import ParamSpec, ParamValue
from dfrc_analysis.sharpness.playability import Shape
from dfrc_analysis.sharpness.scoring import child_scores, expected_score_white
from dfrc_analysis.sharpness.tree import Node, Tree, walk
from dfrc_analysis.sharpness.variants import (
    MetricInfo,
    MetricValue,
    Variant,
    VariantResult,
)

Status = Literal["root_only", "pruned", "full"]
ParamMap = dict[str, ParamValue]

BASE_METRICS = (
    MetricInfo(
        key="score_white",
        label="White expected score",
        kind="score",
        description="White's expected score for the node position.",
    ),
    MetricInfo(
        key="chooser_score",
        label="Chooser score",
        kind="score",
        description="Expected score for the side that chose the incoming move.",
    ),
    MetricInfo(
        key="gap",
        label="Gap to best sibling",
        kind="scalar",
        description="Best sibling chooser score minus this node's chooser score.",
    ),
)


class PositionSummary(msgspec.Struct, frozen=True):
    key: str
    white_id: int
    black_id: int
    white: str
    black: str
    root_cp: int | None
    root_mate: int | None
    nodes: int
    depth: int
    status: Status
    moves_known: bool


class VariantInfo(msgspec.Struct, frozen=True):
    name: str
    label: str
    description: str
    params: list[ParamSpec]
    metrics: list[MetricInfo]


class TreeNodeDTO(msgspec.Struct, frozen=True):
    id: int
    depth: int
    label: str
    san: str | None
    fen: str | None
    legal_moves: int | None
    white_to_move: bool
    eval_cp: int | None
    mate: int | None
    metrics: dict[str, MetricValue]
    children: list["TreeNodeDTO"]


class AnalysisRequest(msgspec.Struct, frozen=True):
    variant: str
    params: ParamMap = msgspec.field(default_factory=dict)


class AnalysisResponse(msgspec.Struct, frozen=True):
    position: PositionSummary
    variant: str
    params: ParamMap
    white: float | None
    black: float | None
    total: float | None
    metrics: list[MetricInfo]
    tree: TreeNodeDTO


class CompareColumn(msgspec.Struct, frozen=True):
    variant: str
    params: ParamMap = msgspec.field(default_factory=dict)
    label: str | None = None
    good: Annotated[float, msgspec.Meta(ge=0)] = 0.0
    cap: Annotated[float, msgspec.Meta(gt=0, le=100)] = 1.0
    shape: Shape = "linear"


class CompareRequest(msgspec.Struct, frozen=True):
    columns: Annotated[list[CompareColumn], msgspec.Meta(min_length=1, max_length=8)]
    include_root_only: bool = False
    balance_threshold: Annotated[int, msgspec.Meta(ge=1, le=500)] = 50


class ColumnStats(msgspec.Struct, frozen=True):
    suggested_cap: float | None
    corr_balance: float | None
    corr_forgiveness: float | None


class ColumnInfo(msgspec.Struct, frozen=True):
    label: str
    variant: str
    params: ParamMap
    stats: ColumnStats


class SharpnessValues(msgspec.Struct, frozen=True):
    white: float | None
    total: float | None
    black: float | None
    playability: float | None
    forgiveness: float | None


class CompareRow(msgspec.Struct, frozen=True):
    position: PositionSummary
    values: list[SharpnessValues]
    balance: float | None


class CompareResponse(msgspec.Struct, frozen=True):
    columns: list[ColumnInfo]
    rows: list[CompareRow]
    correlations: list[list[float | None]]


def summarize(tree: Tree) -> PositionSummary:
    """Summarise a tree's size and completeness."""
    nodes = list(walk(tree.root))
    max_depth = max(node.depth for node in nodes)
    pruned = any(not n.children and n.depth < max_depth for n in nodes)
    if len(nodes) == 1:
        status: Status = "root_only"
    else:
        status = "pruned" if pruned else "full"
    return PositionSummary(
        key=tree.key,
        white_id=tree.white_id,
        black_id=tree.black_id,
        white=tree.white,
        black=tree.black,
        root_cp=tree.root.eval_cp,
        root_mate=tree.root.mate,
        nodes=len(nodes),
        depth=max_depth,
        status=status,
        moves_known=tree.moves_known,
    )


def variant_info(variant: Variant) -> VariantInfo:
    return VariantInfo(
        name=variant.name,
        label=variant.label,
        description=variant.description,
        params=list(variant.params),
        metrics=list(variant.metrics),
    )


def tree_dto(
    node: Node,
    variant: Variant,
    result: VariantResult,
    chooser: float | None = None,
    gap: float | None = None,
) -> TreeNodeDTO:
    """Convert a node to its DTO, adding base metrics and the variant's metrics."""
    own = result.node_metrics.get(node.id, {})
    metrics: dict[str, MetricValue] = {
        "score_white": expected_score_white(node.eval_cp, node.mate),
        "chooser_score": chooser,
        "gap": gap,
    }
    metrics.update({m.key: own.get(m.key) for m in variant.metrics})

    scores = {child.id: score for child, score in child_scores(node)}
    best = max(scores.values(), default=None)
    children = []
    for child in node.children:
        score = scores.get(child.id)
        child_gap = None if score is None or best is None else best - score
        children.append(tree_dto(child, variant, result, score, child_gap))
    return TreeNodeDTO(
        id=node.id,
        depth=node.depth,
        label=node.label,
        san=node.san,
        fen=node.fen,
        legal_moves=node.legal_moves,
        white_to_move=node.white_to_move,
        eval_cp=node.eval_cp,
        mate=node.mate,
        metrics=metrics,
        children=children,
    )
