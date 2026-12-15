import math
import random
from types import MappingProxyType

import pytest

from dfrc_analysis.sharpness.criteria import (
    CRITERIA,
    Criterion,
    Scorer,
    default_scorers,
    score,
)
from dfrc_analysis.sharpness.scorecard import scorecard_table
from dfrc_analysis.sharpness.study import kd_study, study_table
from dfrc_analysis.sharpness.synthetic import (
    gap_tree,
    loss_tree,
    mirror_spec,
    perturb,
    population,
    shift,
)
from dfrc_analysis.sharpness.tree import Tree, engine_calls, truncate, walk

EXPECTED_FAILURES = MappingProxyType(
    {
        "playable_lines": MappingProxyType(
            {
                "R6": "two good + three -400 is sharper than one good + four -400; blunders count as missed options",
                "R7": "exclude mode jumps from 1 to 0 at obvious_to",
                "R11": "absolute band judges reached lines by drifted evals",
                "R15": "absolute band",
                "R16": "reach is zero for moves beyond band_bad",
            },
        ),
        "relative_lines": MappingProxyType(
            {
                "R13": "rank stability 0.94 is just below the 0.95 target",
            },
        ),
        "line_traps": MappingProxyType(
            {
                "R7": "stricter band: up to 0.06 change per cp (target 0.05)",
                "R12": "signal 0.79 on the gap generator, just below 0.8",
                "R13": "at 20 cp noise; holds rank 0.94 at the measured 6-8 cp",
            },
        ),
    },
)
SCORER_NAME = "playable_lines"
SCORER_NAMES = tuple(EXPECTED_FAILURES)


def default_scorer(name: str = SCORER_NAME) -> Scorer:
    return next(scorer for scorer in default_scorers() if scorer.name == name)


def criterion_params() -> list:
    params = []
    for name in SCORER_NAMES:
        for criterion in CRITERIA:
            marks = []
            reason = EXPECTED_FAILURES[name].get(criterion.id)
            if reason is not None:
                marks.append(pytest.mark.xfail(strict=True, reason=reason))
            params.append(
                pytest.param(name, criterion, marks=marks, id=f"{name}-{criterion.id}"),
            )
    return params


@pytest.mark.parametrize(("name", "criterion"), criterion_params())
def test_criterion(name: str, criterion: Criterion) -> None:
    result = criterion.evaluate(default_scorer(name))
    if criterion.kind == "report":
        assert result.passed is None
        assert math.isfinite(result.value)
        return
    assert result.passed, result.detail


def test_criteria_ids_are_unique_and_expected_failures_exist() -> None:
    ids = [criterion.id for criterion in CRITERIA]
    assert len(set(ids)) == len(ids)
    for failures in EXPECTED_FAILURES.values():
        assert failures.keys() <= set(ids)


def full_tree() -> Tree:
    wide = (0.0, 5.0, 10.0, 15.0, 20.0)
    return loss_tree(0, [wide] * 3)


def test_engine_calls_counts_nodes_with_children() -> None:
    assert engine_calls(full_tree()) == 31


def test_truncate_limits_calls_and_config() -> None:
    cut = truncate(full_tree(), k=2, d=2)
    assert engine_calls(cut) == 3
    assert max(node.depth for node in walk(cut.root)) == 2
    assert cut.cfg.num_top_moves_per_ply == [2, 2]
    assert cut.cfg.analysis_depth_ply == 2


def test_truncate_keeps_best_children_for_both_colours() -> None:
    white_losses = (0.0, 30.0, 10.0, 20.0, 40.0)
    black_losses = (0.0, 50.0, 25.0, 10.0, 40.0)
    cut = truncate(loss_tree(0, [white_losses, black_losses]), k=2, d=2)
    assert sorted(child.eval_cp for child in cut.root.children) == [-10, 0]
    for child in cut.root.children:
        base = child.eval_cp
        assert sorted(g.eval_cp for g in child.children) == [base, base + 10]


def test_truncate_does_not_modify_input() -> None:
    tree = full_tree()
    truncate(tree, k=1, d=1)
    assert engine_calls(tree) == 31


def reference_trees(count: int = 12) -> list[Tree]:
    rng = random.Random(5)
    return [gap_tree(rng, 5, 4)[1] for _ in range(count)]


def test_kd_study_full_config_reproduces_reference() -> None:
    results = kd_study(
        reference_trees(),
        default_scorer(),
        [(5, 4)],
        cutoff=0.3,
        rng=random.Random(0),
        n_boot=20,
    )
    (full,) = results
    assert full.spearman == pytest.approx(1.0)
    assert full.agreement == pytest.approx(1.0)


def test_kd_study_smaller_configs_cost_less() -> None:
    configs = [(2, 2), (3, 3), (5, 4)]
    results = kd_study(
        reference_trees(),
        default_scorer(),
        configs,
        cutoff=0.3,
        rng=random.Random(0),
        n_boot=20,
    )
    calls = [result.mean_calls for result in results]
    assert calls == sorted(calls)
    assert len(set(calls)) == len(calls)
    assert all(result.agreement is not None for result in results)
    table = study_table(results)
    assert table.count("\n") == len(configs) + 1


def outlier_trees() -> list[Tree]:
    wide = (0.0, 5.0, 10.0, 15.0, 20.0)
    narrow = (0.0, 120.0, 120.0, 120.0, 120.0)
    return [loss_tree(0, [narrow] * 3), *(loss_tree(0, [wide] * 3) for _ in range(3))]


def test_kd_study_full_config_finds_every_outlier() -> None:
    (full,) = kd_study(
        outlier_trees(),
        default_scorer(),
        [(5, 3)],
        cutoff=0.3,
        rng=random.Random(0),
        n_boot=20,
    )
    assert full.flagged_reference >= 1
    assert full.flagged_config == full.flagged_reference
    assert full.recall == pytest.approx(1.0)
    assert full.precision == pytest.approx(1.0)
    assert "flagged (ref/cfg)" in study_table([full])


def test_kd_study_recall_is_none_when_nothing_is_flagged() -> None:
    wide = (0.0, 5.0, 10.0, 15.0, 20.0)
    (full,) = kd_study(
        [loss_tree(0, [wide] * 3) for _ in range(3)],
        default_scorer(),
        [(5, 3)],
        cutoff=0.3,
        rng=random.Random(0),
        n_boot=20,
    )
    assert full.flagged_reference == 0
    assert full.flagged_config == 0
    assert full.recall is None
    assert full.precision is None


def test_scorecard_contains_every_criterion() -> None:
    table = scorecard_table(CRITERIA, [default_scorer()])
    for criterion in CRITERIA:
        assert f"| {criterion.id} |" in table
    assert SCORER_NAME in table


def test_mirror_spec_swaps_colours() -> None:
    a, b, c, d = (0.0,), (1.0,), (2.0,), (3.0,)
    assert mirror_spec((a, b, c, d)) == (b, a, d, c)
    with pytest.raises(ValueError):
        mirror_spec((a, b, c))


def test_perturb_keeps_root_and_is_seeded() -> None:
    tree = full_tree()
    first = perturb(tree, random.Random(1), 20)
    again = perturb(tree, random.Random(1), 20)
    assert first.root.eval_cp == 0
    assert [n.eval_cp for n in walk(first.root)] == [
        n.eval_cp for n in walk(again.root)
    ]
    assert [n.eval_cp for n in walk(first.root)] != [n.eval_cp for n in walk(tree.root)]


def test_shift_moves_every_eval() -> None:
    tree = full_tree()
    moved = shift(tree, 30)
    pairs = zip(walk(tree.root), walk(moved.root), strict=True)
    assert all(b.eval_cp == a.eval_cp + 30 for a, b in pairs)


@pytest.mark.parametrize("name", SCORER_NAMES)
def test_scores_stay_in_unit_range_on_populations(name: str) -> None:
    scorer = default_scorer(name)
    for hidden, tree in population(gap_tree, random.Random(3), 20):
        assert hidden >= 3.0
        result = score(scorer, tree)
        for value in (result.white, result.black, result.total):
            assert value is None or 0.0 <= value <= 1.0
