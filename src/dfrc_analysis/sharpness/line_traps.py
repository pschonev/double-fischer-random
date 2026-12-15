from collections.abc import Mapping

from dfrc_analysis.sharpness.params import ParamValue
from dfrc_analysis.sharpness.relative import (
    RelativeSettings,
    choice_probs,
    judge_node,
    relative_settings,
)
from dfrc_analysis.sharpness.tree import Node, Tree
from dfrc_analysis.sharpness.variants import NodeMetrics, VariantResult, combine_colours

DECISIONS_PER_SIDE = 2


def compute_line_traps(tree: Tree, params: Mapping[str, ParamValue]) -> VariantResult:
    """Chance that a side meets a sharp decision somewhere along the line, normalised to two decisions."""
    settings = relative_settings(params)
    depth = tree.cfg.analysis_depth_ply
    decisions = {True: (depth + 1) // 2, False: depth // 2}
    sides = {
        white: _normalised(_trap_chance(tree.root, settings, white), decisions[white])
        if _has_decision(tree.root, settings, white)
        else None
        for white in (True, False)
    }
    white, black = sides[True], sides[False]
    total = combine_colours(white, black, str(params["combine"]))
    return VariantResult(white, black, total, _node_metrics(tree.root, settings))


def _has_decision(node: Node, settings: RelativeSettings, white: bool) -> bool:
    judged = judge_node(node, settings)
    if judged is None:
        return False
    if node.white_to_move == white:
        return True
    return any(_has_decision(child, settings, white) for child in judged.considered)


def _trap_chance(node: Node, settings: RelativeSettings, white: bool) -> float:
    return 1.0 - _survival(node, settings, white)


def _survival(node: Node, settings: RelativeSettings, white: bool) -> float:
    judged = judge_node(node, settings)
    if judged is None:
        return 1.0
    here = 1.0
    if node.white_to_move == white:
        here = 1.0 - judged.decision * judged.sharpness
    probs = choice_probs(judged.losses, settings.tau)
    onward = sum(
        p * _survival(child, settings, white)
        for child, p in zip(judged.considered, probs, strict=True)
    )
    return here * onward


def _normalised(chance: float, decisions: int) -> float | None:
    """Rescale a trap chance over `decisions` own moves to DECISIONS_PER_SIDE (R10)."""
    if decisions == 0:
        return None
    return 1.0 - (1.0 - chance) ** (DECISIONS_PER_SIDE / decisions)


def _node_metrics(root: Node, settings: RelativeSettings) -> NodeMetrics:
    metrics: NodeMetrics = {}
    stack: list[tuple[Node, float, float | None]] = [(root, 1.0, None)]
    while stack:
        node, reach, prob = stack.pop()
        judged = judge_node(node, settings)
        metrics[node.id] = {
            "reach": reach,
            "choice_prob": prob,
            "decision": None if judged is None else judged.decision,
            "node_sharpness": None if judged is None else judged.sharpness,
            "trap": None if judged is None else judged.decision * judged.sharpness,
        }
        if judged is None:
            continue
        probs = choice_probs(judged.losses, settings.tau)
        stack.extend(
            (child, reach * p, p)
            for child, p in zip(judged.considered, probs, strict=True)
        )
    return metrics
