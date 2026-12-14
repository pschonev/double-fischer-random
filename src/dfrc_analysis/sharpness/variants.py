import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

from dfrc_analysis.sharpness.params import ParamSpec, ParamValue
from dfrc_analysis.sharpness.playability import Shape, ramp
from dfrc_analysis.sharpness.scoring import child_scores
from dfrc_analysis.sharpness.tree import Node, Tree, cp_white, walk
from dfrc_analysis.utils import generalized_mean

MetricKind = Literal["score", "scalar", "flag"]
MetricValue = float | bool | None
NodeMetrics = dict[int, dict[str, MetricValue]]
Costs = list[tuple[float, float]]
JudgedNode = tuple[float, float, float]

MIN_WEIGHT_SUM = 1e-9
MIN_CHOICES = 2


@dataclass(frozen=True)
class MetricInfo:
    key: str
    label: str
    kind: MetricKind
    description: str


@dataclass(frozen=True)
class VariantResult:
    white: float | None
    black: float | None
    total: float | None
    node_metrics: NodeMetrics


@dataclass(frozen=True)
class Variant:
    name: str
    label: str
    description: str
    params: tuple[ParamSpec, ...]
    metrics: tuple[MetricInfo, ...]
    compute: Callable[[Tree, Mapping[str, ParamValue]], VariantResult]


def compute_count_v1(tree: Tree, params: Mapping[str, ParamValue]) -> VariantResult:
    """Count balanced nodes per colour, as in analysis/eval.py."""
    threshold = int(params["threshold"])
    nodes = [node for node in walk(tree.root) if node.depth > 0]
    balanced = {
        node.id: node.eval_cp is not None and abs(node.eval_cp) <= threshold
        for node in nodes
    }
    white_count = sum(balanced[n.id] for n in nodes if n.depth % 2 == 1)
    black_count = sum(balanced[n.id] for n in nodes if n.depth % 2 == 0)

    moves_per_ply = tree.cfg.num_top_moves_per_ply
    white_max, black_max = _max_nodes_per_color(moves_per_ply)
    depth_ply = tree.cfg.analysis_depth_ply
    white = _count_sharpness(white_count, (depth_ply + 1) // 2, white_max)
    black = _count_sharpness(black_count, depth_ply // 2, black_max)
    total = None
    if white is not None and black is not None:
        total = 1.0 - float(generalized_mean(1.0 - white, 1.0 - black, p=-1))
    metrics: NodeMetrics = {n.id: {"balanced": balanced[n.id]} for n in nodes}
    return VariantResult(white, black, total, metrics)


def _max_nodes_per_color(moves_per_ply: list[int]) -> tuple[int, int]:
    totals = [0, 0]
    product = 1
    for ply, moves in enumerate(moves_per_ply):
        product *= moves
        totals[ply % 2] += product
    return totals[0], totals[1]


def _count_sharpness(count: int, min_nodes: int, max_nodes: int) -> float | None:
    if count == 0:
        return None
    if count <= min_nodes:
        return 1.0
    return 1.0 - count / max_nodes


def compute_regret(tree: Tree, params: Mapping[str, ParamValue]) -> VariantResult:
    """Reach-weighted regret of the choosing side, per colour."""
    tau = float(params["tau"])
    top_k = int(params["k"])
    second_best = params["regret_kind"] == "second_best"
    average = params["aggregate"] == "average"
    exclude_forced = bool(params["exclude_forced"])

    metrics: NodeMetrics = {}
    white_costs: Costs = []
    black_costs: Costs = []
    stack: list[tuple[Node, float, float | None]] = [(tree.root, 1.0, None)]
    while stack:
        node, reach, prob = stack.pop()
        kept = sorted(child_scores(node), key=lambda pair: pair[1], reverse=True)
        kept = kept[:top_k]
        if not kept:
            metrics[node.id] = {"reach": reach, "choice_prob": prob, "regret": None}
            continue
        scores = [score for _, score in kept]
        forced = exclude_forced and node.legal_moves == 1
        regret = _regret(scores, second_best=second_best, forced=forced)
        metrics[node.id] = {"reach": reach, "choice_prob": prob, "regret": regret}
        if reach > 0:
            costs = white_costs if node.white_to_move else black_costs
            costs.append((reach, regret))
        kept_ids = {child.id for child, _ in kept}
        for child in node.children:
            if child.id not in kept_ids:
                metrics[child.id] = {
                    "reach": 0.0,
                    "choice_prob": 0.0,
                    "regret": None,
                }
        probs = _softmax(scores, tau)
        for (child, _), p in zip(kept, probs, strict=True):
            stack.append((child, reach * p, p))

    white = _aggregate(white_costs, average=average)
    black = _aggregate(black_costs, average=average)
    total = combine_colours(white, black, str(params["combine"]))
    return VariantResult(white, black, total, metrics)


def _regret(scores: list[float], *, second_best: bool, forced: bool) -> float:
    if len(scores) < 2 or forced:  # noqa: PLR2004
        return 0.0
    if second_best:
        return scores[0] - scores[1]
    return sum(scores[0] - score for score in scores[1:]) / (len(scores) - 1)


def _softmax(scores: list[float], tau: float) -> list[float]:
    top = max(scores)
    weights = [math.exp((score - top) / tau) for score in scores]
    total = sum(weights)
    return [weight / total for weight in weights]


def _aggregate(costs: Costs, *, average: bool) -> float | None:
    if not costs:
        return None
    weighted = sum(weight * cost for weight, cost in costs)
    if not average:
        return weighted
    total_weight = sum(weight for weight, _ in costs)
    return weighted / total_weight if total_weight > 0 else None


def combine_colours(white: float | None, black: float | None, how: str) -> float | None:
    """Combine per-colour sharpness into one total; None if either colour is missing."""
    if white is None or black is None:
        return None
    if how == "worst":
        return max(white, black)
    if how == "mean":
        return (white + black) / 2
    if how == "harmonic":
        headroom = generalized_mean(1.0 - min(white, 1.0), 1.0 - min(black, 1.0), p=-1)
        return 1.0 - float(headroom)
    raise ValueError(f"unknown combine mode: {how}")


@dataclass(frozen=True)
class _PlayableSettings:
    band_good: float
    band_bad: float
    taper: Shape
    top_k: int
    obvious_from: float
    obvious_to: float
    exclude_trivial: bool


@dataclass(frozen=True)
class _Choice:
    considered: tuple[Node, ...]
    weights: tuple[float, ...]
    n_eff: float
    triviality: float
    sharpness: float


def compute_playable_lines(
    tree: Tree,
    params: Mapping[str, ParamValue],
) -> VariantResult:
    """Reach-weighted effective count of playable replies at non-trivial choices."""
    settings = _playable_settings(params)
    metrics: NodeMetrics = {}
    white_nodes: list[JudgedNode] = []
    black_nodes: list[JudgedNode] = []
    stack: list[tuple[Node, float, float | None, float | None]] = [
        (tree.root, 1.0, None, None),
    ]
    while stack:
        node, reach, prob, weight = stack.pop()
        choice = _judge(node, settings)
        metrics[node.id] = _line_metrics(weight, reach, prob, choice)
        if choice is None:
            continue
        if reach > 0:
            judged = (reach, choice.triviality, choice.sharpness)
            (white_nodes if node.white_to_move else black_nodes).append(judged)
        considered_ids = {child.id for child in choice.considered}
        for child in node.children:
            if child.id not in considered_ids:
                weight_off = _playable_weight(child, settings)
                metrics[child.id] = _line_metrics(weight_off, 0.0, 0.0, None)
        shares = _shares(choice.weights)
        for child, child_weight, share in zip(
            choice.considered,
            choice.weights,
            shares,
            strict=True,
        ):
            stack.append((child, reach * share, share, child_weight))

    white = _line_value(white_nodes, exclude_trivial=settings.exclude_trivial)
    black = _line_value(black_nodes, exclude_trivial=settings.exclude_trivial)
    total = combine_colours(white, black, str(params["combine"]))
    return VariantResult(white, black, total, metrics)


def _playable_settings(params: Mapping[str, ParamValue]) -> _PlayableSettings:
    settings = _PlayableSettings(
        band_good=float(params["band_good"]),
        band_bad=float(params["band_bad"]),
        taper="linear" if params["taper"] == "linear" else "logistic",
        top_k=int(params["k"]),
        obvious_from=float(params["obvious_from"]),
        obvious_to=float(params["obvious_to"]),
        exclude_trivial=params["trivial_mode"] == "exclude",
    )
    if settings.band_bad <= settings.band_good:
        raise ValueError("band_bad must be greater than band_good")
    if settings.obvious_to <= settings.obvious_from:
        raise ValueError("obvious_to must be greater than obvious_from")
    return settings


def _playable_weight(node: Node, settings: _PlayableSettings) -> float:
    cp = cp_white(node)
    if cp is None or node.mate is not None:
        return 0.0
    return ramp(abs(cp), settings.band_good, settings.band_bad, settings.taper)


def _chooser_cps(node: Node) -> list[tuple[Node, float]]:
    pairs = []
    for child in node.children:
        cp = cp_white(child)
        if cp is not None:
            pairs.append((child, cp if node.white_to_move else -cp))
    return pairs


def _judge(node: Node, settings: _PlayableSettings) -> _Choice | None:
    ranked = sorted(_chooser_cps(node), key=lambda pair: pair[1], reverse=True)
    ranked = ranked[: settings.top_k]
    if not ranked:
        return None
    considered = tuple(child for child, _ in ranked)
    weights = tuple(_playable_weight(child, settings) for child in considered)
    n_eff = sum(weights)
    if len(ranked) < MIN_CHOICES or node.legal_moves == 1:
        triviality = 1.0
    else:
        gap = ranked[0][1] - ranked[1][1]
        obvious = ramp(gap, settings.obvious_from, settings.obvious_to, settings.taper)
        triviality = 1.0 - obvious
    sharpness = _node_sharpness(n_eff, len(ranked))
    return _Choice(considered, weights, n_eff, triviality, sharpness)


def _node_sharpness(n_eff: float, considered: int) -> float:
    if n_eff <= 1:
        return 1.0
    return max(0.0, (1 / n_eff - 1 / considered) / (1 - 1 / considered))


def _shares(weights: tuple[float, ...]) -> list[float]:
    total = sum(weights)
    if total < MIN_WEIGHT_SUM:
        return [1 / len(weights)] * len(weights)
    return [weight / total for weight in weights]


def _line_metrics(
    weight: float | None,
    reach: float,
    prob: float | None,
    choice: _Choice | None,
) -> dict[str, MetricValue]:
    return {
        "playable_weight": weight,
        "reach": reach,
        "choice_prob": prob,
        "n_eff": None if choice is None else choice.n_eff,
        "triviality": None if choice is None else choice.triviality,
        "node_sharpness": None if choice is None else choice.sharpness,
    }


def _line_value(nodes: list[JudgedNode], *, exclude_trivial: bool) -> float | None:
    if not nodes:
        return None
    weighted = sum(reach * (1.0 - triviality) * s for reach, triviality, s in nodes)
    if not exclude_trivial:
        return weighted / sum(reach for reach, _, _ in nodes)
    total = sum(reach * (1.0 - triviality) for reach, triviality, _ in nodes)
    return weighted / total if total >= MIN_WEIGHT_SUM else 0.0
