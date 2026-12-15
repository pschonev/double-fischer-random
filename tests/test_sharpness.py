import statistics
from itertools import count
from pathlib import Path

import msgspec
import pytest
from legacy_data import LEGACY_DIR as ANALYSIS_DIR

from dfrc_analysis.analysis.config import AnalysisConfig, load_config
from dfrc_analysis.analysis.eval import (
    calculate_balance_score,
    calculate_position_sharpness,
)
from dfrc_analysis.analysis.results import (
    AnalysisData,
    AnalysisParams,
    PositionAnalysis,
    PositionNode,
)
from dfrc_analysis.db.build_models import convert_analysis_tree
from dfrc_analysis.sharpness.params import resolve_params
from dfrc_analysis.sharpness.playability import (
    Shape,
    balance_score,
    forgiveness,
    playability,
    ramp,
    suggest_cap,
)
from dfrc_analysis.sharpness.registry import find_variant
from dfrc_analysis.sharpness.synthetic import loss_tree, shift
from dfrc_analysis.sharpness.tree import Node, Tree, walk
from dfrc_analysis.sharpness.variants import VariantResult
from dfrc_analysis.utils import generalized_mean
from dfrc_analysis.web.loader import load_tree, load_trees

CFG = AnalysisConfig(
    stockfish_version="17",
    analysis_depth_ply=3,
    stockfish_depth_per_ply=[1, 1, 1],
    num_top_moves_per_ply=[5, 5, 5],
    root_threshold=50,
    prune_threshold=50,
)

Spec = tuple[int, list["Spec"]]


def build_node(spec: Spec, depth: int, ids, legal_moves: int | None = None) -> Node:
    cp, kids = spec
    node_id = next(ids)
    children = tuple(build_node(kid, depth + 1, ids) for kid in kids)
    return Node(node_id, depth, "x", None, None, legal_moves, cp, None, children)


def make_tree(spec: Spec, root_legal_moves: int | None = None) -> Tree:
    root = build_node(spec, 0, count(), root_legal_moves)
    return Tree("t", 0, 0, "w", "b", CFG, True, root)


def run(tree: Tree, name: str, **raw) -> VariantResult:
    variant = find_variant(name)
    return variant.compute(tree, resolve_params(variant.params, raw))


def layered_spec(cp: int, depth: int, plies: int, *, sharp: bool) -> Spec:
    """Uniform 5-ary tree; sharp: only the first reply is good for the chooser."""
    if depth == plies:
        return (cp, [])
    bad = -400 if depth % 2 == 0 else 400
    child_cps = [0, bad, bad, bad, bad] if sharp else [0] * 5
    return (cp, [layered_spec(c, depth + 1, plies, sharp=sharp) for c in child_cps])


def reply_node(*, sharp: bool) -> Spec:
    replies = [(0, []), (400, []), (400, []), (400, []), (400, [])]
    return (0, replies if sharp else [(0, [])] * 5)


def two_ply_tree(sharp_flags: list[bool]) -> Tree:
    return make_tree((0, [reply_node(sharp=flag) for flag in sharp_flags]))


def test_softmax_reach_sums_to_one_and_multiplies() -> None:
    best = (100, [(0, []), (30, []), (-50, [])])
    tree = make_tree((0, [best, (50, []), (0, [])]))
    metrics = run(tree, "regret", tau=0.1).node_metrics
    root = tree.root
    first, second, third = root.children
    assert sum(metrics[c.id]["choice_prob"] for c in root.children) == pytest.approx(1)
    assert metrics[first.id]["reach"] == pytest.approx(metrics[first.id]["choice_prob"])
    assert metrics[first.id]["choice_prob"] > metrics[second.id]["choice_prob"]
    assert metrics[second.id]["choice_prob"] > metrics[third.id]["choice_prob"]
    for grandchild in first.children:
        expected = metrics[first.id]["reach"] * metrics[grandchild.id]["choice_prob"]
        assert metrics[grandchild.id]["reach"] == pytest.approx(expected)


def test_one_clear_best_move_is_sharper_than_equal_moves() -> None:
    sharp = run(make_tree(layered_spec(0, 0, 3, sharp=True)), "regret")
    open_ = run(make_tree(layered_spec(0, 0, 3, sharp=False)), "regret")
    assert open_.white == pytest.approx(0)
    assert open_.black == pytest.approx(0)
    assert sharp.white > 0.2
    assert sharp.total > open_.total


def test_forced_node_has_no_regret_only_when_excluded() -> None:
    spec = (0, [(0, []), (-400, []), (-400, []), (-400, [])])
    tree = make_tree(spec, root_legal_moves=1)
    excluded = run(tree, "regret", exclude_forced=True).node_metrics
    included = run(tree, "regret", exclude_forced=False).node_metrics
    assert excluded[tree.root.id]["regret"] == 0.0
    assert included[tree.root.id]["regret"] > 0.1


def test_mixed_replies_score_between_all_sharp_and_all_open() -> None:
    all_sharp = run(two_ply_tree([True] * 5), "regret").total
    mixed = run(two_ply_tree([False, True, True, True, True]), "regret").total
    all_open = run(two_ply_tree([False] * 5), "regret").total
    assert all_open < mixed < all_sharp


def test_average_stays_in_unit_range_and_sum_is_not_smaller() -> None:
    tree = make_tree(layered_spec(0, 0, 3, sharp=True))
    average = run(tree, "regret", aggregate="average")
    total = run(tree, "regret", aggregate="sum")
    for value in (average.white, average.black, average.total):
        assert 0.0 <= value <= 1.0
    assert total.white > average.white
    assert total.black >= average.black - 1e-9


def test_resolve_params_fills_defaults_and_rejects_bad_input() -> None:
    specs = find_variant("regret").params
    resolved = resolve_params(specs, {"k": 3})
    assert resolved["k"] == 3
    assert resolved["tau"] == 0.05
    assert resolved["combine"] == "harmonic"
    bad_inputs = [
        {"nope": 1},
        {"tau": 0.0},
        {"tau": 2.0},
        {"k": 1},
        {"k": 2.5},
        {"k": True},
        {"regret_kind": "worst"},
        {"exclude_forced": "yes"},
    ]
    for raw in bad_inputs:
        with pytest.raises(ValueError):
            resolve_params(specs, raw)


def assert_close(actual: float | None, expected: float | None) -> None:
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected)


@pytest.mark.parametrize("threshold", [30, 50])
def test_count_v1_matches_legacy_sharpness(threshold: int) -> None:
    checked = 0
    for path in sorted(ANALYSIS_DIR.glob("*.json")):
        data = msgspec.json.decode(path.read_bytes(), type=AnalysisData)
        if not data.analysis_tree.children:
            continue
        cfg = load_config(data.params.cfg_id)
        nodes = convert_analysis_tree(data.params, data.analysis_tree)
        expected = calculate_position_sharpness(nodes, cfg, threshold)
        actual = run(load_tree(path), "count_v1", threshold=threshold)
        assert_close(actual.white, expected.white)
        assert_close(actual.black, expected.black)
        assert_close(actual.total, expected.total)
        checked += 1
    assert checked == 34


@pytest.mark.parametrize("threshold", [10, 30, 50, 120])
def test_balance_score_matches_pipeline(threshold: int) -> None:
    for cp in [0, 1, 5, 25, 49, 50, 51, 80, 300, -7, -50, -400]:
        expected = calculate_balance_score(cp, None, threshold=threshold)
        assert balance_score(cp, None, threshold) == pytest.approx(expected)
    assert balance_score(None, 3, threshold) == 1.0
    assert balance_score(None, -3, threshold) == 1.0
    assert balance_score(None, None, threshold) is None


def test_playability_matches_pipeline_formula_on_real_files() -> None:
    checked = 0
    for path in sorted(ANALYSIS_DIR.glob("*.json")):
        data = msgspec.json.decode(path.read_bytes(), type=AnalysisData)
        root = data.analysis_tree.analysis
        cfg = load_config(data.params.cfg_id)
        sharpness = calculate_position_sharpness(
            convert_analysis_tree(data.params, data.analysis_tree),
            cfg,
            50,
        )
        pipeline_balance = calculate_balance_score(root.cpl, root.mate, threshold=50)
        expected = 0.0
        if sharpness.total is not None:
            expected = generalized_mean(pipeline_balance, 1 - sharpness.total, p=-1)
        tree = load_tree(path)
        total = run(tree, "count_v1", threshold=50).total
        balance = balance_score(tree.root.eval_cp, tree.root.mate, 50)
        score = forgiveness(total, 0.0, 1.0, "linear")
        assert playability(balance, score) == pytest.approx(expected)
        if not tree.root.children:
            assert playability(balance, score) == 0.0
        checked += 1
    assert checked == 73


def test_forgiveness_clamps_totals_above_one() -> None:
    assert forgiveness(3.0, 0.0, 1.0, "linear") == 0.0
    assert playability(0.5, forgiveness(3.0, 0.0, 1.0, "linear")) == 0.0
    assert forgiveness(None, 0.0, 1.0, "linear") is None
    assert playability(0.5, None) == 0.0


@pytest.mark.parametrize("cap", [10, 50, 120])
def test_logistic_ramp_from_zero_equals_balance_score(cap: int) -> None:
    for x in [0, 3, 10, 25, 49, 50, 80, 300]:
        assert ramp(x, 0.0, cap, "logistic") == pytest.approx(
            balance_score(x, None, cap),
        )


def test_linear_ramp_from_zero_to_one_is_complement_of_clamped_total() -> None:
    for x in [0.0, 0.2, 0.5, 1.0, 3.0]:
        assert ramp(x, 0.0, 1.0, "linear") == pytest.approx(1 - min(x, 1.0))


def test_ramp_respects_good_anchor() -> None:
    assert ramp(0.1, 0.1, 0.5, "linear") == 1.0
    assert ramp(0.5, 0.1, 0.5, "linear") == 0.0
    assert ramp(0.3, 0.1, 0.5, "logistic") == pytest.approx(0.5)


def regret_totals() -> list[float]:
    totals = [
        run(tree, "regret").total
        for tree in load_trees(ANALYSIS_DIR).values()
        if tree.root.children
    ]
    return [t for t in totals if t is not None]


@pytest.mark.parametrize("shape", ["linear", "logistic"])
def test_suggest_cap_puts_median_forgiveness_at_half(shape: Shape) -> None:
    totals = regret_totals()
    assert len(totals) >= 3
    cap = suggest_cap(totals, 0.0, shape)
    assert cap is not None
    median = statistics.median(ramp(x, 0.0, cap, shape) for x in totals)
    assert median == pytest.approx(0.5, abs=1e-3)
    if shape == "linear":
        assert cap == pytest.approx(2 * statistics.median(totals), rel=1e-6)


def test_suggest_cap_returns_none_without_solution() -> None:
    assert suggest_cap([0.1, 0.2], 0.0, "linear") is None
    assert suggest_cap([0.0, 0.0, 0.0, 0.5], 0.0, "linear") is None


def test_loader_classifies_every_analysis_file() -> None:
    trees = load_trees(ANALYSIS_DIR)
    root_only = [t for t in trees.values() if not t.root.children]
    usable = [t for t in trees.values() if t.root.children]
    assert len(root_only) == 39
    assert len(usable) == 34
    assert all(not t.moves_known for t in usable)
    for tree in usable:
        assert tree.root.fen is not None
        assert tree.root.legal_moves is not None


def write_analysis(path: Path, tree: PositionNode) -> None:
    params = AnalysisParams(white_id=0, black_id=0, threads=1, hash=16, cfg_id="XS")
    data = AnalysisData(params=params, analyzer="test", analysis_tree=tree)
    path.write_bytes(msgspec.json.encode(data))


def position_node(move: str, children: list[PositionNode]) -> PositionNode:
    return PositionNode(move, children, PositionAnalysis(cpl=0, mate=None, pv=None))


def test_loader_replays_new_format_moves(tmp_path: Path) -> None:
    leaf = position_node("e7e5", [])
    root = position_node("root", [position_node("e2e4", [leaf])])
    path = tmp_path / "new.json"
    write_analysis(path, root)
    tree = load_tree(path)
    first = tree.root.children[0]
    assert tree.moves_known
    assert first.san == "e4"
    assert first.fen is not None
    assert first.legal_moves is not None
    assert first.children[0].san == "e5"
    assert [n.id for n in (tree.root, first, first.children[0])] == [0, 1, 2]


def test_loader_rejects_illegal_move_in_new_format(tmp_path: Path) -> None:
    leaf = position_node("e2e5", [])
    root = position_node("root", [position_node("e2e4", [leaf])])
    path = tmp_path / "broken.json"
    write_analysis(path, root)
    with pytest.raises(ValueError, match="broken.json"):
        load_tree(path)


LINES = "playable_lines"


def bad_layers(cp: int, depth: int, plies: int, alt: int) -> Spec:
    """Uniform tree: best reply at 0 cp, four alternatives `alt` cp worse for the chooser."""
    if depth == plies:
        return (cp, [])
    sign = -1 if depth % 2 == 0 else 1
    child_cps = [0] + [sign * alt] * 4
    return (cp, [bad_layers(c, depth + 1, plies, alt) for c in child_cps])


def root_metrics(tree: Tree, **raw) -> dict:
    return run(tree, LINES, **raw).node_metrics[tree.root.id]


def test_playable_lines_registered_with_expected_params() -> None:
    variant = find_variant(LINES)
    assert variant.name == LINES
    resolved = resolve_params(variant.params, {})
    assert resolved["band_good"] == 30.0
    assert resolved["band_bad"] == 100.0
    assert resolved["taper"] == "logistic"
    assert resolved["trivial_mode"] == "exclude"


def test_playable_lines_all_replies_playable_is_not_sharp() -> None:
    result = run(make_tree(layered_spec(0, 0, 3, sharp=False)), LINES)
    assert result.white == pytest.approx(0)
    assert result.black == pytest.approx(0)
    assert result.total == pytest.approx(0)


def test_playable_lines_single_playable_reply_is_sharp() -> None:
    tree = make_tree(bad_layers(0, 0, 3, 100))
    result = run(tree, LINES)
    assert result.white == pytest.approx(1.0)
    assert result.black == pytest.approx(1.0)
    assert result.total == pytest.approx(1.0)
    metrics = result.node_metrics[tree.root.id]
    assert metrics["n_eff"] == pytest.approx(1.0)
    assert metrics["node_sharpness"] == pytest.approx(1.0)
    assert metrics["triviality"] == pytest.approx(0.0)


def test_playable_lines_obvious_best_move_is_trivial() -> None:
    tree = make_tree(bad_layers(0, 0, 3, 400))
    result = run(tree, LINES)
    assert result.node_metrics[tree.root.id]["triviality"] == pytest.approx(1.0)
    assert result.white == 0.0
    assert result.black == 0.0
    assert result.total == pytest.approx(0)


def test_playable_lines_forced_choices_are_trivial() -> None:
    single = make_tree((0, [(0, [])]))
    assert root_metrics(single)["triviality"] == 1.0
    assert run(single, LINES).white == 0.0
    spec = (0, [(0, [])] + [(-100, [])] * 4)
    free = make_tree(spec)
    forced = make_tree(spec, root_legal_moves=1)
    assert root_metrics(free)["triviality"] == pytest.approx(0.0)
    assert root_metrics(forced)["triviality"] == 1.0
    assert run(forced, LINES).white == 0.0


def node_sharpness_with_playable(count: int) -> float:
    spec = (0, [(0, [])] * count + [(-300, [])] * (5 - count))
    return root_metrics(make_tree(spec))["node_sharpness"]


def test_playable_lines_second_option_matters_most() -> None:
    values = [node_sharpness_with_playable(n) for n in range(1, 6)]
    assert values[0] == pytest.approx(1.0)
    assert values[4] == pytest.approx(0.0)
    drops = [a - b for a, b in zip(values, values[1:], strict=False)]
    assert all(drop > 0 for drop in drops)
    assert all(a > b for a, b in zip(drops, drops[1:], strict=False))


@pytest.mark.parametrize("taper", ["linear", "logistic"])
def test_playable_weight_tapers_smoothly(taper: str) -> None:
    tree = make_tree((0, [(cp, []) for cp in [30, 45, 60, 75, 100]]))
    metrics = run(tree, LINES, taper=taper).node_metrics
    weights = [metrics[c.id]["playable_weight"] for c in tree.root.children]
    assert weights[0] == pytest.approx(1.0)
    assert weights[-1] == pytest.approx(0.0)
    assert all(a > b for a, b in zip(weights, weights[1:], strict=False))
    assert all(0.0 < w < 1.0 for w in weights[1:-1])
    assert metrics[tree.root.id]["playable_weight"] is None


def test_playable_lines_trivial_descendant_does_not_change_ancestor() -> None:
    alternatives = [(-100, [])] * 4
    trivial_reply = (0, [(0, [])] + [(400, [])] * 4)
    with_subtree = make_tree((0, [trivial_reply, *alternatives]))
    without_subtree = make_tree((0, [(0, []), *alternatives]))
    deep = run(with_subtree, LINES).node_metrics
    shallow = run(without_subtree, LINES).node_metrics
    root_id = with_subtree.root.id
    for key in ("node_sharpness", "triviality", "n_eff"):
        assert deep[root_id][key] == pytest.approx(shallow[root_id][key])
    reply = with_subtree.root.children[0]
    assert deep[reply.id]["triviality"] == pytest.approx(1.0)


def test_playable_lines_trivial_modes_differ() -> None:
    trivial_node = (0, [(0, [])] + [(-400, [])] * 4)
    reply = (0, [trivial_node] + [(100, [])] * 4)
    tree = make_tree((0, [reply] + [(-100, [])] * 4))
    metrics = run(tree, LINES).node_metrics
    assert sum(
        metrics[c.id]["choice_prob"] for c in tree.root.children
    ) == pytest.approx(1)
    assert metrics[tree.root.children[0].children[0].id]["triviality"] == pytest.approx(
        1.0,
    )
    excluded = run(tree, LINES, trivial_mode="exclude")
    zeroed = run(tree, LINES, trivial_mode="zero")
    assert excluded.white == pytest.approx(1.0)
    assert zeroed.white == pytest.approx(0.5)
    assert excluded.black == pytest.approx(zeroed.black)


def test_playable_lines_rejects_bad_params() -> None:
    tree = make_tree(bad_layers(0, 0, 3, 100))
    with pytest.raises(ValueError, match="band_bad"):
        run(tree, LINES, band_good=100.0, band_bad=100.0)
    with pytest.raises(ValueError, match="obvious_to"):
        run(tree, LINES, obvious_from=150.0, obvious_to=100.0)
    specs = find_variant(LINES).params
    bad_inputs = [
        {"taper": "cubic"},
        {"k": 1},
        {"band_bad": 5.0},
        {"trivial_mode": "off"},
    ]
    for raw in bad_inputs:
        with pytest.raises(ValueError):
            resolve_params(specs, raw)


def test_playable_lines_on_real_trees_stays_in_unit_range() -> None:
    for tree in load_trees(ANALYSIS_DIR).values():
        result = run(tree, LINES)
        for value in (result.white, result.black, result.total):
            assert value is None or -1e-9 <= value <= 1.0 + 1e-9


RELATIVE = "relative_lines"


def good_layers(cp: int, depth: int, plies: int, good: int, alt: int) -> Spec:
    """Uniform tree: `good` replies at 0 cp, the other replies `alt` cp worse for the chooser."""
    if depth == plies:
        return (cp, [])
    sign = -1 if depth % 2 == 0 else 1
    child_cps = [0] * good + [sign * alt] * (5 - good)
    return (cp, [good_layers(c, depth + 1, plies, good, alt) for c in child_cps])


def relative_total(good: int, alt: int) -> float:
    return run(make_tree(good_layers(0, 0, 3, good, alt)), RELATIVE).total


def test_relative_lines_registered_with_expected_params() -> None:
    resolved = resolve_params(find_variant(RELATIVE).params, {})
    assert resolved["band_good"] == 30.0
    assert resolved["band_bad"] == 100.0
    assert resolved["obvious_from"] == 150.0
    assert resolved["obvious_to"] == 350.0
    assert resolved["tau_cp"] == 40.0
    assert resolved["k"] == 5
    assert resolved["taper"] == "logistic"
    assert resolved["combine"] == "harmonic"


def test_relative_lines_all_replies_playable_is_not_sharp() -> None:
    result = run(make_tree(layered_spec(0, 0, 3, sharp=False)), RELATIVE)
    assert result.white == pytest.approx(0)
    assert result.black == pytest.approx(0)
    assert result.total == pytest.approx(0)


def test_relative_lines_single_real_option_is_sharp() -> None:
    tree = make_tree(good_layers(0, 0, 3, 1, 120))
    result = run(tree, RELATIVE)
    assert result.total == pytest.approx(1.0, abs=0.01)
    metrics = result.node_metrics[tree.root.id]
    assert metrics["n_eff"] == pytest.approx(1.0)
    assert metrics["decision"] == pytest.approx(1.0)
    assert metrics["loss"] is None
    assert metrics["playable_weight"] is None


def test_relative_lines_obvious_blunders_are_not_options() -> None:
    assert relative_total(1, 400) == pytest.approx(0, abs=0.01)
    assert relative_total(2, 400) == pytest.approx(0, abs=0.01)


def test_relative_lines_shifting_the_tree_keeps_the_total() -> None:
    tree = loss_tree(0, [(0.0, 60.0, 60.0, 60.0, 60.0)] * 3)
    plain = run(tree, RELATIVE).total
    shifted = run(shift(tree, 45), RELATIVE).total
    assert shifted == pytest.approx(plain, abs=0.02)


def test_relative_lines_every_considered_child_is_reachable() -> None:
    tree = make_tree(good_layers(0, 0, 3, 1, 400))
    metrics = run(tree, RELATIVE).node_metrics
    for node in walk(tree.root):
        assert metrics[node.id]["reach"] > 0
        if node.children:
            probs = [metrics[child.id]["choice_prob"] for child in node.children]
            assert sum(probs) == pytest.approx(1)
            assert probs == sorted(probs, reverse=True)


def test_relative_lines_children_beyond_k_have_no_reach() -> None:
    tree = make_tree(good_layers(0, 0, 2, 5, 0))
    metrics = run(tree, RELATIVE, k=2).node_metrics
    reached = [metrics[child.id]["reach"] > 0 for child in tree.root.children]
    assert reached == [True, True, False, False, False]
    assert metrics[tree.root.children[-1].id]["choice_prob"] == 0.0


def test_relative_lines_forced_node_has_no_decision_weight() -> None:
    spec = (0, [(0, [])] + [(-120, [])] * 4)
    forced = run(make_tree(spec, root_legal_moves=1), RELATIVE)
    free = run(make_tree(spec), RELATIVE)
    assert forced.white == pytest.approx(0)
    assert free.white == pytest.approx(1)


def test_relative_lines_rejects_bad_params() -> None:
    tree = make_tree(good_layers(0, 0, 3, 1, 120))
    with pytest.raises(ValueError, match="band_bad"):
        run(tree, RELATIVE, band_good=100.0, band_bad=100.0)
    with pytest.raises(ValueError, match="obvious_to"):
        run(tree, RELATIVE, obvious_from=200.0, obvious_to=150.0)
    with pytest.raises(ValueError, match="obvious_from"):
        run(tree, RELATIVE, band_bad=100.0, obvious_from=50.0)


def test_relative_lines_on_real_trees_stays_in_unit_range() -> None:
    for tree in load_trees(ANALYSIS_DIR).values():
        result = run(tree, RELATIVE)
        for value in (result.white, result.black, result.total):
            assert value is None or -1e-9 <= value <= 1.0 + 1e-9


def line_traps(tree: Tree, **overrides: float) -> VariantResult:
    variant = find_variant("line_traps")
    return variant.compute(tree, resolve_params(variant.params, overrides))


def test_line_traps_single_early_only_move_counts_fully() -> None:
    only_move_first = loss_tree(
        0, [(0.0, 70.0, 75.0, 80.0, 80.0), (0.0, 5.0, 10.0, 15.0, 20.0)] * 2
    )
    averaged = find_variant("relative_lines")
    averaged_white = averaged.compute(
        only_move_first, resolve_params(averaged.params, {})
    ).white
    traps = line_traps(only_move_first)
    assert traps.white is not None
    assert averaged_white is not None
    assert traps.white > 0.9
    assert traps.white > 2 * averaged_white
    assert traps.black is not None
    assert traps.black < 0.05


def test_line_traps_open_tree_and_obvious_blunders_stay_low() -> None:
    open_tree = loss_tree(0, [(0.0, 5.0, 10.0, 15.0, 20.0)] * 4)
    obvious = loss_tree(0, [(0.0, 400.0, 400.0, 400.0, 400.0)] * 4)
    for tree in (open_tree, obvious):
        total = line_traps(tree).total
        assert total is not None
        assert total < 0.05


def test_line_traps_is_stricter_than_the_relative_band() -> None:
    sixty_cp_alternatives = loss_tree(0, [(0.0, 60.0, 60.0, 60.0, 60.0)] * 4)
    strict = line_traps(sixty_cp_alternatives).total
    lenient = line_traps(sixty_cp_alternatives, band_good=30.0, band_bad=100.0).total
    assert strict is not None
    assert lenient is not None
    assert strict > lenient
