from dataclasses import dataclass
from typing import Literal

import msgspec

from dfrc_analysis.analysis.config import AnalysisConfig

Terminal = Literal["checkmate", "stalemate"]
AnalysisMode = Literal["batch", "single"]


class PositionAnalysis(msgspec.Struct):
    """Engine evaluation (White POV); in `PositionNode.analysis` it is the node's own search."""

    cpl: int | None
    mate: int | None
    pv: list[str] | None


class PositionNode(msgspec.Struct):
    """Node in the position analysis tree which represents a halfmove (ply) and its evaluation

    `analysis` is the node's own search (None fields for leaves); `parent_eval` is the
    eval of this move from the parent's shared multipv search (None for the root and
    for legacy files).
    """

    move: str
    children: list["PositionNode"]
    analysis: PositionAnalysis
    parent_eval: PositionAnalysis | None = None
    terminal: Terminal | None = None


@dataclass
class AnalysisParams:
    """Contains the data from an analysis"""

    white_id: int
    black_id: int

    threads: int
    hash: int

    cfg_id: str


class AnalysisMeta(msgspec.Struct):
    """How an analysis was produced."""

    engine: str
    config: AnalysisConfig
    mode: AnalysisMode
    timestamp: str  # UTC ISO 8601


class AnalysisData(msgspec.Struct):
    """Contains the data from an analysis"""

    params: AnalysisParams
    analyzer: str  # github user
    analysis_tree: PositionNode
    meta: AnalysisMeta | None = None


def sibling_eval(node: PositionNode) -> PositionAnalysis:
    """Eval to compare against siblings: the parent's multipv eval, else the node's own."""
    if node.parent_eval is not None:
        return node.parent_eval
    return node.analysis
