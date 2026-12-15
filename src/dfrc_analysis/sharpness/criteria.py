import math
import random
import statistics
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from functools import cache
from itertools import pairwise
from types import MappingProxyType
from typing import Literal

from dfrc_analysis.sharpness.params import ParamValue, resolve_params
from dfrc_analysis.sharpness.playability import forgiveness
from dfrc_analysis.sharpness.rank import spearman
from dfrc_analysis.sharpness.registry import find_variant
from dfrc_analysis.sharpness.synthetic import (
    GENERATORS,
    Losses,
    NodePath,
    PopulationKind,
    build_tree,
    loss_tree,
    mirror_spec,
    perturb,
    population,
    promote_alternative,
    shift,
)
from dfrc_analysis.sharpness.tree import Tree, mover_cp, walk
from dfrc_analysis.sharpness.variants import NodeMetrics, Variant

CriterionKind = Literal["check", "report"]

EPS = 1e-9
PLIES = 3
MOVES = 5
POPULATION_SIZE = 200
RANGE_SAMPLE = 50
REACH_SAMPLE = 40
POPULATION_SEEDS = MappingProxyType({"gap": 11, "count": 12, "mixed": 13})
SEED_EDITS = 21
SEED_NOISE_RANK = 22
SEED_NOISE_SCENARIOS = 23

WIDE: Losses = (0.0, 5.0, 10.0, 15.0, 20.0)
NARROW_MID: Losses = (0.0, 70.0, 70.0, 70.0, 70.0)
TWO_GOOD: Losses = (0.0, 5.0, 400.0, 400.0, 400.0)
THREE_GOOD: Losses = (0.0, 5.0, 10.0, 400.0, 400.0)
BLUNDER_LOSS = 400.0
HEAVY_LOSS = 150.0
REAL_LOSSES = (100.0, 120.0, 150.0)
DEPTHS = (2, 3, 4, 5)

MAX_TOTAL_ALL_PLAYABLE = 0.05
MIN_TOTAL_ONE_LINE = 0.95
MAX_TOTAL_TRIVIAL = 0.05
MIN_SECOND_OPTION_RATIO = 3.0
MAX_STEP = 0.05
MAX_DEPTH_SPREAD = 0.02
MAX_SYMMETRY_GAP = 0.02
MIN_SIGNAL = 0.8
MIN_NOISE_RANK = 0.95
MAX_NOISE_SD = 0.20
CHECKED_POPULATIONS: tuple[PopulationKind, ...] = ("gap", "count")
NOISE_SIGMA = 20.0
NOISE_COPIES = 100
MAX_SHIFT_SPREAD = 0.02
SHIFTS = tuple(range(-45, 46, 15))
RESOLUTION_FLOOR = 0.02
RESOLUTION_CEILING = 0.3
PROB_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Sharpness:
    """Sharpness in [0, 1] per colour and combined; None where the variant has no value."""

    white: float | None
    black: float | None
    total: float | None


@dataclass(frozen=True)
class Scorer:
    """A variant with resolved parameters and the cap that rescales its raw value to [0, 1]."""

    name: str
    variant: Variant
    params: dict[str, ParamValue]
    cap: float


@dataclass(frozen=True)
class CriterionResult:
    value: float
    passed: bool | None
    detail: str


@dataclass(frozen=True)
class Criterion:
    id: str
    title: str
    statement: str
    kind: CriterionKind
    target: str
    evaluate: Callable[[Scorer], CriterionResult]


def _make_scorer(variant_name: str, cap: float) -> Scorer:
    variant = find_variant(variant_name)
    return Scorer(variant_name, variant, resolve_params(variant.params, {}), cap)


def default_scorers() -> tuple[Scorer, ...]:
    """Default parameters of each variant with the viewer's rescaling caps."""
    return (
        _make_scorer("count_v1", 1.0),
        _make_scorer("regret", 0.04),
        _make_scorer("playable_lines", 1.0),
        _make_scorer("relative_lines", 1.0),
        _make_scorer("line_traps", 1.0),
    )


def _sharpness(raw: float | None, cap: float) -> float | None:
    forgiving = forgiveness(raw, 0.0, cap, "linear")
    return None if forgiving is None else 1.0 - forgiving


def score(scorer: Scorer, tree: Tree) -> Sharpness:
    """Sharpness in [0, 1] of `tree`: 1 minus the forgiveness of the raw value."""
    result = scorer.variant.compute(tree, scorer.params)
    return Sharpness(
        _sharpness(result.white, scorer.cap),
        _sharpness(result.black, scorer.cap),
        _sharpness(result.total, scorer.cap),
    )


def _nan(value: float | None) -> float:
    return math.nan if value is None else value


def _total(scorer: Scorer, tree: Tree) -> float:
    return _nan(score(scorer, tree).total)


def _totals(scorer: Scorer, trees: Iterable[Tree]) -> list[float]:
    totals = (score(scorer, tree).total for tree in trees)
    return [total for total in totals if total is not None]


def _highest(values: Iterable[float]) -> float:
    items = list(values)
    if not items or any(math.isnan(v) for v in items):
        return math.nan
    return max(items)


def _lowest(values: Iterable[float]) -> float:
    items = list(values)
    if not items or any(math.isnan(v) for v in items):
        return math.nan
    return min(items)


def _spread(values: Sequence[float]) -> float:
    return _highest(values) - _lowest(values)


def _with_playable(playable: int) -> Losses:
    return tuple(WIDE[:playable]) + (HEAVY_LOSS,) * (MOVES - playable)


def one_good(loss: float) -> Losses:
    """One good move and four alternatives losing `loss`."""
    return (0.0, loss, loss, loss, loss)


@cache
def uniform(spec: Losses, plies: int = PLIES) -> Tree:
    """Uniform tree with `spec` at every ply, root eval 0."""
    return loss_tree(0, [spec] * plies)


@cache
def forced_tree() -> Tree:
    """One legal move at every ply."""
    return loss_tree(0, [(0.0,)] * PLIES, legal_moves=1)


@cache
def population_of(kind: PopulationKind) -> tuple[tuple[float, Tree], ...]:
    """Fixed-seed population of POPULATION_SIZE (hidden difficulty, tree) pairs."""
    rng = random.Random(POPULATION_SEEDS[kind])
    return population(GENERATORS[kind], rng, POPULATION_SIZE)


def _range_scenarios() -> list[Tree]:
    return [
        uniform(WIDE),
        uniform(one_good(60.0)),
        uniform(one_good(BLUNDER_LOSS)),
        uniform(TWO_GOOD),
        uniform(THREE_GOOD),
        uniform(NARROW_MID),
        forced_tree(),
        shift(uniform(WIDE), 80),
        shift(uniform(one_good(120.0)), -90),
    ]


def _unit_range(scorer: Scorer) -> CriterionResult:
    trees = _range_scenarios()
    for kind in GENERATORS:
        trees.extend(tree for _, tree in population_of(kind)[:RANGE_SAMPLE])
    raw = (scorer.variant.compute(tree, scorer.params) for tree in trees)
    values = [v for r in raw for v in (r.white, r.black, r.total) if v is not None]
    if not values:
        return CriterionResult(math.nan, passed=False, detail="no scores")
    low, high = min(values), max(values)
    outside = max(0.0, -low, high - 1.0)
    return CriterionResult(
        outside,
        outside <= EPS,
        f"raw min {low:.3f}, max {high:.3f}",
    )


def _all_playable(scorer: Scorer) -> CriterionResult:
    totals = [_total(scorer, uniform(WIDE, plies)) for plies in DEPTHS]
    worst = _highest(totals)
    return CriterionResult(
        worst,
        worst <= MAX_TOTAL_ALL_PLAYABLE,
        _listing("d", DEPTHS, totals),
    )


def _one_line(scorer: Scorer) -> CriterionResult:
    totals = [_total(scorer, uniform(one_good(loss))) for loss in REAL_LOSSES]
    worst = _lowest(totals)
    detail = _listing("loss", REAL_LOSSES, totals)
    return CriterionResult(worst, worst >= MIN_TOTAL_ONE_LINE, detail)


def _trivial(scorer: Scorer) -> CriterionResult:
    forced = _total(scorer, forced_tree())
    blunders = _total(scorer, uniform(one_good(BLUNDER_LOSS)))
    worst = _highest([forced, blunders])
    detail = f"forced {forced:.3f}, one good + four -400 {blunders:.3f}"
    return CriterionResult(worst, worst <= MAX_TOTAL_TRIVIAL, detail)


def _second_option_ratio(totals: Sequence[float]) -> tuple[bool, float]:
    non_increasing = all(b <= a + EPS for a, b in pairwise(totals))
    first_drop = totals[0] - totals[1]
    last_drop = totals[3] - totals[4]
    if math.isnan(first_drop) or math.isnan(last_drop):
        return False, math.nan
    if last_drop <= EPS:
        return non_increasing, math.inf if first_drop > EPS else 0.0
    return non_increasing, first_drop / last_drop


def _second_option(scorer: Scorer) -> CriterionResult:
    counts = range(1, MOVES + 1)
    single = [
        _nan(score(scorer, loss_tree(0, [_with_playable(n)])).white) for n in counts
    ]
    layered = [_total(scorer, uniform(_with_playable(n))) for n in counts]
    outcomes = [_second_option_ratio(totals) for totals in (single, layered)]
    ratio = _lowest(r for _, r in outcomes)
    passed = all(ok for ok, _ in outcomes) and ratio >= MIN_SECOND_OPTION_RATIO
    detail = f"single {_listing('n', counts, single)}; uniform {_listing('n', counts, layered)}"
    return CriterionResult(ratio, passed, detail)


def _local_sharpness(scorer: Scorer, tree: Tree, node_id: int) -> float | None:
    """Sharpness of one node's own decision: its mover's score on the node and its leaf replies."""
    node = next(n for n in walk(tree.root) if n.id == node_id)
    replies = tuple(replace(child, children=()) for child in node.children)
    local = replace(tree, root=replace(node, children=replies))
    result = score(scorer, local)
    return result.white if node.white_to_move else result.black


def _raised(low: float | None, high: float | None) -> bool | None:
    if low is None or high is None:
        return None
    return high > low + EPS


def _more_playable(scorer: Scorer) -> CriterionResult:
    rng = random.Random(SEED_EDITS)
    blunders_tree = uniform(one_good(BLUNDER_LOSS))
    edits = [(blunders_tree, uniform(TWO_GOOD), blunders_tree.root.id)]
    for _, tree in population_of("count"):
        promotion = promote_alternative(tree, rng)
        if promotion is not None:
            edits.append((tree, promotion.tree, promotion.node_id))
    local = [
        _raised(
            _local_sharpness(scorer, before, node_id),
            _local_sharpness(scorer, after, node_id),
        )
        for before, after, node_id in edits
    ]
    whole = [
        _raised(score(scorer, before).total, score(scorer, after).total)
        for before, after, _ in edits
    ]
    local_known = [flag for flag in local if flag is not None]
    whole_known = [flag for flag in whole if flag is not None]
    if not local_known:
        return CriterionResult(math.nan, passed=False, detail="no comparable edits")
    local_raised = sum(local_known)
    detail = (
        f"{local_raised} of {len(local_known)} edited nodes got sharper; "
        f"whole tree rose in {sum(whole_known)} of {len(whole_known)} (information only)"
    )
    return CriterionResult(
        local_raised / len(local_known),
        local_raised == 0,
        detail,
    )


def _max_step(totals: Sequence[float]) -> float:
    return _highest(abs(b - a) for a, b in pairwise(totals))


def _smooth(scorer: Scorer) -> CriterionResult:
    losses = range(401)
    plain = [_total(scorer, uniform(one_good(float(x)))) for x in losses]
    wide_root = [
        _total(scorer, loss_tree(0, [WIDE, one_good(float(x)), one_good(float(x))]))
        for x in losses
    ]
    steps = (_max_step(plain), _max_step(wide_root))
    worst = _highest(steps)
    detail = f"one good {steps[0]:.3f}, wide root {steps[1]:.3f} per 1 cp"
    return CriterionResult(worst, worst <= MAX_STEP, detail)


def _narrow_black_nodes(narrow_count: int) -> Tree:
    def children(
        depth: int,
        _cp: int,
        path: NodePath,
    ) -> list[tuple[float, int | None]]:
        narrow = depth == 1 and path[0] < narrow_count
        return [(loss, None) for loss in (NARROW_MID if narrow else WIDE)]

    return build_tree(0, [MOVES] * PLIES, children)


def _per_node_judgement(scorer: Scorer) -> CriterionResult:
    counts = range(MOVES + 1)
    blacks = [_nan(score(scorer, _narrow_black_nodes(n)).black) for n in counts]
    smallest = _lowest(b - a for a, b in pairwise(blacks))
    return CriterionResult(smallest, smallest > EPS, _listing("narrow", counts, blacks))


def _narrow_white_node(depth_wanted: int, path_wanted: NodePath) -> Tree:
    def children(
        depth: int,
        _cp: int,
        path: NodePath,
    ) -> list[tuple[float, int | None]]:
        narrow = depth == depth_wanted and path == path_wanted
        return [(loss, None) for loss in (NARROW_MID if narrow else WIDE)]

    return build_tree(0, [MOVES] * PLIES, children)


def _early_weighs_more(scorer: Scorer) -> CriterionResult:
    early = _nan(score(scorer, _narrow_white_node(0, ())).white)
    late = _nan(score(scorer, _narrow_white_node(2, (0, 0))).white)
    return CriterionResult(
        early - late,
        early - late > EPS,
        f"early {early:.3f}, late {late:.3f}",
    )


def _depth_independent(scorer: Scorer) -> CriterionResult:
    structures = {
        "(0,5,150,150,150)": (0.0, 5.0, 150.0, 150.0, 150.0),
        "(0,5,10,150,150)": (0.0, 5.0, 10.0, 150.0, 150.0),
    }
    spreads = {
        name: _spread([_total(scorer, uniform(spec, plies)) for plies in DEPTHS])
        for name, spec in structures.items()
    }
    worst = _highest(spreads.values())
    detail = ", ".join(f"{name} {spread:.3f}" for name, spread in spreads.items())
    return CriterionResult(worst, worst <= MAX_DEPTH_SPREAD, detail)


SYMMETRY_SPECS: tuple[tuple[Losses, ...], ...] = (
    (NARROW_MID, WIDE, WIDE, WIDE),
    (TWO_GOOD, WIDE, NARROW_MID, WIDE),
    (one_good(120.0), THREE_GOOD, WIDE, one_good(150.0)),
    (WIDE, one_good(150.0), THREE_GOOD, NARROW_MID),
)


def _symmetry_gap(scorer: Scorer, spec: tuple[Losses, ...]) -> float:
    plain = score(scorer, loss_tree(0, spec))
    mirrored = score(scorer, loss_tree(0, mirror_spec(spec)))
    return _highest(
        [
            abs(_nan(plain.white) - _nan(mirrored.black)),
            abs(_nan(plain.black) - _nan(mirrored.white)),
        ],
    )


def _colour_symmetric(scorer: Scorer) -> CriterionResult:
    gaps = [_symmetry_gap(scorer, spec) for spec in SYMMETRY_SPECS]
    worst = _highest(gaps)
    detail = _listing("spec", range(1, len(gaps) + 1), gaps)
    return CriterionResult(worst, worst <= MAX_SYMMETRY_GAP, detail)


def _signal(scorer: Scorer) -> CriterionResult:
    correlations: dict[str, float] = {}
    for kind in GENERATORS:
        pairs = [(score(scorer, t).total, hidden) for hidden, t in population_of(kind)]
        known = [(total, hidden) for total, hidden in pairs if total is not None]
        rho = spearman([t for t, _ in known], [h for _, h in known])
        correlations[kind] = _nan(rho)
    worst = _lowest(correlations[kind] for kind in CHECKED_POPULATIONS)
    detail = ", ".join(
        f"{kind} {rho:.2f}"
        for kind, rho in correlations.items()
        if kind in CHECKED_POPULATIONS
    )
    detail += f"; mixed {correlations['mixed']:.2f} (report only: forced moves and blunders lower sharpness by design)"
    return CriterionResult(worst, worst >= MIN_SIGNAL, detail)


def _noise_rank_stability(scorer: Scorer) -> float:
    rng = random.Random(SEED_NOISE_RANK)
    clean: list[float] = []
    noisy: list[float] = []
    for _, tree in population_of("gap"):
        before = score(scorer, tree).total
        after = score(scorer, perturb(tree, rng, NOISE_SIGMA)).total
        if before is not None and after is not None:
            clean.append(before)
            noisy.append(after)
    return _nan(spearman(clean, noisy))


def _noise_scenarios() -> list[Tree]:
    losses = (60.0, 80.0, 120.0, 190.0)
    return [
        *(uniform(one_good(loss)) for loss in losses),
        uniform(TWO_GOOD),
        uniform(WIDE),
    ]


def _noise_sd(scorer: Scorer, tree: Tree, rng: random.Random) -> float:
    copies = (perturb(tree, rng, NOISE_SIGMA) for _ in range(NOISE_COPIES))
    totals = _totals(scorer, copies)
    return statistics.stdev(totals) if len(totals) > 1 else math.nan


def _noise_robust(scorer: Scorer) -> CriterionResult:
    rank = _noise_rank_stability(scorer)
    rng = random.Random(SEED_NOISE_SCENARIOS)
    worst_sd = _highest(_noise_sd(scorer, tree, rng) for tree in _noise_scenarios())
    passed = rank >= MIN_NOISE_RANK and worst_sd <= MAX_NOISE_SD
    detail = f"rank stability {rank:.2f}, worst sd {worst_sd:.3f} (sigma {NOISE_SIGMA:.0f} cp)"
    return CriterionResult(rank, passed, detail)


def _resolution(scorer: Scorer) -> CriterionResult:
    totals = _totals(scorer, (tree for _, tree in population_of("gap")))
    if not totals:
        return CriterionResult(math.nan, None, "no scores")
    share = sum(total <= RESOLUTION_FLOOR for total in totals) / len(totals)
    middle = [total for total in totals if total <= RESOLUTION_CEILING]
    iqr = math.nan
    if len(middle) > 1:
        q1, _, q3 = statistics.quantiles(middle, n=4)
        iqr = q3 - q1
    detail = f"IQR among totals <= {RESOLUTION_CEILING}: {iqr:.3f} (n={len(middle)})"
    return CriterionResult(share, None, detail)


def _shift_structures() -> dict[str, Losses]:
    return {
        "all wide": WIDE,
        "one good, four lose 60": one_good(60.0),
        "two good, three lose 150": (0.0, 5.0, 150.0, 150.0, 150.0),
    }


def _relative_judgement(scorer: Scorer) -> CriterionResult:
    spreads = {
        name: _spread(
            [_total(scorer, shift(uniform(spec), offset)) for offset in SHIFTS],
        )
        for name, spec in _shift_structures().items()
    }
    worst = _highest(spreads.values())
    detail = ", ".join(f"{name} {spread:.3f}" for name, spread in spreads.items())
    return CriterionResult(worst, worst <= MAX_SHIFT_SPREAD, detail)


def _metric(metrics: NodeMetrics, node_id: int, key: str) -> float:
    value = metrics.get(node_id, {}).get(key)
    return 0.0 if value is None else float(value)


def _reach_counts(scorer: Scorer, tree: Tree) -> tuple[int, int, int]:
    metrics = scorer.variant.compute(tree, scorer.params).node_metrics
    top_k = int(scorer.params["k"])
    considered = unreachable = disordered = 0
    for node in walk(tree.root):
        if not node.children or _metric(metrics, node.id, "reach") <= 0:
            continue
        ranked = sorted(node.children, key=lambda c: mover_cp(node, c), reverse=True)[
            :top_k
        ]
        probs = [_metric(metrics, child.id, "choice_prob") for child in ranked]
        considered += len(ranked)
        unreachable += sum(_metric(metrics, child.id, "reach") <= 0 for child in ranked)
        disordered += any(b > a + PROB_TOLERANCE for a, b in pairwise(probs))
    return considered, unreachable, disordered


def _nobody_perfect(scorer: Scorer) -> CriterionResult:
    keys = {metric.key for metric in scorer.variant.metrics}
    if not {"reach", "choice_prob"} <= keys:
        return CriterionResult(math.nan, None, "no reach model")
    trees = [uniform(one_good(120.0))]
    trees.extend(tree for _, tree in population_of("gap")[:REACH_SAMPLE])
    counts = [_reach_counts(scorer, tree) for tree in trees]
    considered = sum(c for c, _, _ in counts)
    unreachable = sum(u for _, u, _ in counts)
    disordered = sum(d for _, _, d in counts)
    share = unreachable / considered if considered else math.nan
    detail = (
        f"{unreachable} of {considered} considered moves unreachable, "
        f"{disordered} nodes out of order"
    )
    return CriterionResult(share, unreachable == 0 and disordered == 0, detail)


def _listing(label: str, keys: Iterable[object], values: Iterable[float]) -> str:
    return ", ".join(
        f"{label}={key}: {value:.3f}" for key, value in zip(keys, values, strict=True)
    )


CRITERIA: tuple[Criterion, ...] = (
    Criterion(
        "R1",
        "Scores in [0,1]",
        "Every sharpness value stays between 0 and 1.",
        "check",
        "min >= 0 and max <= 1",
        _unit_range,
    ),
    Criterion(
        "R2",
        "All playable is not sharp",
        "If every top move at every ply is playable, sharpness is near 0.",
        "check",
        "max total <= 0.05",
        _all_playable,
    ),
    Criterion(
        "R3",
        "One real line is sharp",
        "One good move and four clearly worse alternatives at every ply gives sharpness near 1.",
        "check",
        "min total >= 0.95",
        _one_line,
    ),
    Criterion(
        "R4",
        "Trivial lines are not sharp",
        "Forced moves and moves where every alternative is a huge blunder do not count as sharp.",
        "check",
        "max total <= 0.05",
        _trivial,
    ),
    Criterion(
        "R5",
        "Second option matters most",
        "Sharpness never rises with more playable moves and drops most from one to two.",
        "check",
        "non-increasing and (s1-s2)/(s4-s5) >= 3",
        _second_option,
    ),
    Criterion(
        "R6",
        "More playable is never sharper",
        "Turning a mistake into a playable move never makes that decision sharper.",
        "check",
        "share of edited nodes whose own sharpness rises = 0",
        _more_playable,
    ),
    Criterion(
        "R7",
        "Smooth",
        "A 1 cp change in how bad the alternatives are never jumps the score.",
        "check",
        "max change per 1 cp <= 0.05",
        _smooth,
    ),
    Criterion(
        "R8",
        "Per-node judgement",
        "Each additional narrow node raises the colour's sharpness.",
        "check",
        "strictly increasing in narrow node count",
        _per_node_judgement,
    ),
    Criterion(
        "R9",
        "Early narrowness weighs more",
        "One narrow node on the first move is sharper than one narrow node three plies in.",
        "check",
        "white(early) > white(late)",
        _early_weighs_more,
    ),
    Criterion(
        "R10",
        "Depth independence",
        "The same per-ply structure scores the same at every depth from 2 to 5.",
        "check",
        "max spread over depth <= 0.02",
        _depth_independent,
    ),
    Criterion(
        "R11",
        "Colour symmetry",
        "A structure and its colour-swapped mirror give the swapped colour scores.",
        "check",
        "max difference <= 0.02",
        _colour_symmetric,
    ),
    Criterion(
        "R12",
        "Signal",
        "The score ranks positions by their hidden difficulty.",
        "check",
        "min Spearman over gap and count >= 0.8 (mixed report only)",
        _signal,
    ),
    Criterion(
        "R13",
        "Noise robustness",
        "Small engine noise barely changes ranks or single scores.",
        "check",
        "rank stability >= 0.95 and worst sd <= 0.20",
        _noise_robust,
    ),
    Criterion(
        "R14",
        "Resolution among good positions",
        "Positions that all pass still get different scores.",
        "report",
        "share with total <= 0.02 (lower is better), IQR in detail",
        _resolution,
    ),
    Criterion(
        "R15",
        "Relative judgement",
        "A move is judged by what it loses against the best move, not by where the eval lands.",
        "check",
        "max spread over offsets <= 0.02",
        _relative_judgement,
    ),
    Criterion(
        "R16",
        "Nobody is perfect",
        "Every considered move can be played; worse moves are chosen no more often than better ones.",
        "check",
        "no unreachable moves, no out-of-order nodes",
        _nobody_perfect,
    ),
)
