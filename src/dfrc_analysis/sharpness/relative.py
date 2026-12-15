import math
from collections.abc import Mapping
from dataclasses import dataclass

from dfrc_analysis.sharpness.params import ParamValue
from dfrc_analysis.sharpness.playability import Shape, ramp
from dfrc_analysis.sharpness.scoring import child_scores, score_loss
from dfrc_analysis.sharpness.tree import Node, Tree
from dfrc_analysis.sharpness.variants import (
    MetricValue,
    NodeMetrics,
    VariantResult,
    combine_colours,
)

ColourNode = tuple[float, float, float]
StackItem = tuple[Node, float, float | None, float | None, float | None]


@dataclass(frozen=True)
class RelativeSettings:
    band_good: float
    band_bad: float
    obvious_from: float
    obvious_to: float
    tau: float
    taper: Shape
    top_k: int


@dataclass(frozen=True)
class _Judged:
    considered: tuple[Node, ...]
    losses: tuple[float, ...]
    weights: tuple[float, ...]
    n_eff: float
    options: float
    decision: float
    sharpness: float


def compute_relative_lines(
    tree: Tree,
    params: Mapping[str, ParamValue],
) -> VariantResult:
    """Decision-weighted effective count of playable replies, judged by loss against the best reply."""
    settings = relative_settings(params)
    metrics: NodeMetrics = {}
    white_nodes: list[ColourNode] = []
    black_nodes: list[ColourNode] = []
    stack: list[StackItem] = [(tree.root, 1.0, None, None, None)]
    while stack:
        node, reach, prob, loss, weight = stack.pop()
        judged = judge_node(node, settings)
        metrics[node.id] = _relative_metrics(reach, prob, loss, weight, judged)
        if judged is None:
            continue
        colour_nodes = white_nodes if node.white_to_move else black_nodes
        colour_nodes.append((reach, judged.decision, judged.sharpness))
        considered_ids = {child.id for child in judged.considered}
        for child in node.children:
            if child.id not in considered_ids:
                metrics[child.id] = _relative_metrics(0.0, 0.0, None, None, None)
        probs = choice_probs(judged.losses, settings.tau)
        for child, p, child_loss, child_weight in zip(
            judged.considered,
            probs,
            judged.losses,
            judged.weights,
            strict=True,
        ):
            stack.append((child, reach * p, p, child_loss, child_weight))

    white = _colour_value(white_nodes)
    black = _colour_value(black_nodes)
    total = combine_colours(white, black, str(params["combine"]))
    return VariantResult(white, black, total, metrics)


def relative_settings(params: Mapping[str, ParamValue]) -> RelativeSettings:
    band_good = float(params["band_good"])
    band_bad = float(params["band_bad"])
    obvious_from = float(params["obvious_from"])
    obvious_to = float(params["obvious_to"])
    if band_bad <= band_good:
        raise ValueError("band_bad must be greater than band_good")
    if obvious_to <= obvious_from:
        raise ValueError("obvious_to must be greater than obvious_from")
    if obvious_from < band_bad:
        raise ValueError("obvious_from must be at least band_bad")
    return RelativeSettings(
        band_good=score_loss(band_good),
        band_bad=score_loss(band_bad),
        obvious_from=score_loss(obvious_from),
        obvious_to=score_loss(obvious_to),
        tau=score_loss(float(params["tau_cp"])),
        taper="linear" if params["taper"] == "linear" else "logistic",
        top_k=int(params["k"]),
    )


def judge_node(node: Node, settings: RelativeSettings) -> _Judged | None:
    ranked = sorted(child_scores(node), key=lambda pair: pair[1], reverse=True)
    ranked = ranked[: settings.top_k]
    if not ranked:
        return None
    best = ranked[0][1]
    losses = tuple(best - score for _, score in ranked)
    weights = tuple(
        ramp(loss, settings.band_good, settings.band_bad, settings.taper)
        for loss in losses
    )
    options = sum(
        ramp(loss, settings.obvious_from, settings.obvious_to, settings.taper)
        for loss in losses
    )
    n_eff = sum(weights)
    forced = node.legal_moves == 1 or len(ranked) == 1
    decision = 0.0 if forced else min(max(options - 1.0, 0.0), 1.0)
    return _Judged(
        considered=tuple(child for child, _ in ranked),
        losses=losses,
        weights=weights,
        n_eff=n_eff,
        options=options,
        decision=decision,
        sharpness=_node_sharpness(n_eff, options),
    )


def _node_sharpness(n_eff: float, options: float) -> float:
    if n_eff <= 1 or options <= 1:
        return 1.0
    return max(0.0, (1 / n_eff - 1 / options) / (1 - 1 / options))


def choice_probs(losses: tuple[float, ...], tau: float) -> list[float]:
    weights = [math.exp(-loss / tau) for loss in losses]
    total = sum(weights)
    return [weight / total for weight in weights]


def _relative_metrics(
    reach: float,
    prob: float | None,
    loss: float | None,
    weight: float | None,
    judged: _Judged | None,
) -> dict[str, MetricValue]:
    return {
        "reach": reach,
        "choice_prob": prob,
        "loss": loss,
        "playable_weight": weight,
        "n_eff": None if judged is None else judged.n_eff,
        "options": None if judged is None else judged.options,
        "decision": None if judged is None else judged.decision,
        "node_sharpness": None if judged is None else judged.sharpness,
    }


def _colour_value(nodes: list[ColourNode]) -> float | None:
    if not nodes:
        return None
    weighted = sum(reach * decision * s for reach, decision, s in nodes)
    return weighted / sum(reach for reach, _, _ in nodes)
