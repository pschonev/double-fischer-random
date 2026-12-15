import logging
import random
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

from cyclopts import App

from dfrc_analysis.runs.layout import RESULTS_DIR
from dfrc_analysis.sharpness.criteria import Scorer, default_scorers, score
from dfrc_analysis.sharpness.rank import spearman
from dfrc_analysis.sharpness.synthetic import gap_tree
from dfrc_analysis.sharpness.tree import Tree, engine_calls, truncate, walk
from dfrc_analysis.web.loader import load_trees

logger = logging.getLogger(__name__)

KdConfig = tuple[int, int]
CI_LOW_Q = 0.025
CI_HIGH_Q = 0.975
REFERENCE_K = 8
REFERENCE_D = 6
STUDY_KS = range(2, REFERENCE_K + 1)
STUDY_DS = range(2, REFERENCE_D + 1)
DEFAULT_CUTOFF = 0.3
DEFAULT_FLAG_AT = 0.2


@dataclass(frozen=True)
class ConfigResult:
    """How well a truncated (k, d) analysis reproduces the reference scores."""

    k: int
    d: int
    spearman: float | None
    ci_low: float | None
    ci_high: float | None
    agreement: float | None
    mean_calls: float
    recall: float | None
    precision: float | None
    flagged_reference: int
    flagged_config: int


def _paired_totals(
    reference: Sequence[float | None],
    candidate: Sequence[float | None],
) -> list[tuple[float, float]]:
    both = zip(reference, candidate, strict=True)
    return [(a, b) for a, b in both if a is not None and b is not None]


def _rank_correlation(pairs: Sequence[tuple[float, float]]) -> float | None:
    return spearman([a for a, _ in pairs], [b for _, b in pairs])


def _bootstrap_ci(
    pairs: Sequence[tuple[float, float]],
    rng: random.Random,
    n_boot: int,
) -> tuple[float | None, float | None]:
    draws = (rng.choices(pairs, k=len(pairs)) for _ in range(n_boot))
    values = sorted(rho for rho in map(_rank_correlation, draws) if rho is not None)
    if not values:
        return None, None
    last = len(values) - 1
    return values[round(CI_LOW_Q * last)], values[round(CI_HIGH_Q * last)]


def _agreement(pairs: Sequence[tuple[float, float]], cutoff: float) -> float | None:
    if not pairs:
        return None
    return sum((a <= cutoff) == (b <= cutoff) for a, b in pairs) / len(pairs)


def _flag_counts(
    pairs: Sequence[tuple[float, float]],
    flag_at: float,
) -> tuple[int, int, int]:
    """Counts of (reference-flagged, config-flagged, flagged by both)."""
    flagged_reference = sum(a >= flag_at for a, _ in pairs)
    flagged_config = sum(b >= flag_at for _, b in pairs)
    flagged_both = sum(a >= flag_at and b >= flag_at for a, b in pairs)
    return flagged_reference, flagged_config, flagged_both


def _share(part: int, whole: int) -> float | None:
    return None if whole == 0 else part / whole


def kd_study(
    reference: Sequence[Tree],
    scorer: Scorer,
    configs: Sequence[KdConfig],
    cutoff: float,
    rng: random.Random,
    n_boot: int = 500,
    flag_at: float = DEFAULT_FLAG_AT,
) -> list[ConfigResult]:
    """Compare each truncated (k, d) against the untruncated reference totals."""
    if not reference:
        raise ValueError("reference needs at least one tree")
    reference_totals = [score(scorer, tree).total for tree in reference]
    results = []
    for k, d in configs:
        trimmed = [truncate(tree, k, d) for tree in reference]
        totals = [score(scorer, tree).total for tree in trimmed]
        pairs = _paired_totals(reference_totals, totals)
        low, high = _bootstrap_ci(pairs, rng, n_boot)
        calls = statistics.mean(engine_calls(tree) for tree in trimmed)
        rho = _rank_correlation(pairs)
        agreement = _agreement(pairs, cutoff)
        n_ref, n_cfg, n_both = _flag_counts(pairs, flag_at)
        results.append(
            ConfigResult(
                k,
                d,
                rho,
                low,
                high,
                agreement,
                calls,
                _share(n_both, n_ref),
                _share(n_both, n_cfg),
                n_ref,
                n_cfg,
            ),
        )
    return results


def _fmt(value: float | None, spec: str = ".3f") -> str:
    return "n/a" if value is None else format(value, spec)


def study_table(results: Sequence[ConfigResult]) -> str:
    """Markdown table sorted by cost (mean engine calls per position)."""
    header = [
        "k",
        "d",
        "calls",
        "Spearman",
        "95% CI",
        "agreement",
        "recall",
        "precision",
        "flagged (ref/cfg)",
    ]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for r in sorted(results, key=lambda r: (r.mean_calls, r.k, r.d)):
        interval = f"[{_fmt(r.ci_low, '.2f')}, {_fmt(r.ci_high, '.2f')}]"
        calls = f"{r.mean_calls:.0f}"
        row = [
            str(r.k),
            str(r.d),
            calls,
            _fmt(r.spearman),
            interval,
            _fmt(r.agreement),
            _fmt(r.recall),
            _fmt(r.precision),
            f"{r.flagged_reference}/{r.flagged_config}",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _load_reference(analysis_dir: Path, results_dir: Path) -> list[Tree]:
    trees = load_trees(analysis_dir, results_dir)
    return [tree for tree in trees.values() if tree.root.children]


def _synthetic_reference(count: int, seed: int) -> list[Tree]:
    rng = random.Random(seed)
    return [gap_tree(rng, REFERENCE_K, REFERENCE_D)[1] for _ in range(count)]


def _tree_size(tree: Tree) -> KdConfig:
    nodes = list(walk(tree.root))
    return max(len(n.children) for n in nodes), max(n.depth for n in nodes)


def _configs_within(reference: Sequence[Tree]) -> list[KdConfig]:
    """Study configs no larger than the widest and deepest reference tree."""
    sizes = [_tree_size(tree) for tree in reference]
    max_k = max(k for k, _ in sizes)
    max_d = max(d for _, d in sizes)
    return [(k, d) for k, d in product(STUDY_KS, STUDY_DS) if k <= max_k and d <= max_d]


def _find_scorer(name: str) -> Scorer:
    """Default scorer with k widened to the reference width, so truncation decides k."""
    for scorer in default_scorers():
        if scorer.name == name:
            if "k" not in scorer.params:
                return scorer
            return replace(scorer, params={**scorer.params, "k": REFERENCE_K})
    raise ValueError(f"unknown scorer: {name}")


def run(
    analysis_dir: Path | None = None,
    synthetic: int | None = None,
    seed: int = 0,
    scorer: str = "playable_lines",
    cutoff: float = DEFAULT_CUTOFF,
    flag_at: float = DEFAULT_FLAG_AT,
    results_dir: Path = RESULTS_DIR,
) -> None:
    """Print the k/d study for analysed trees (--analysis-dir plus packed --results-dir) or synthetic ones (--synthetic N)."""
    if (analysis_dir is None) == (synthetic is None):
        raise ValueError("pass exactly one of --analysis-dir and --synthetic")
    if analysis_dir is not None:
        reference = _load_reference(analysis_dir, results_dir)
    else:
        reference = _synthetic_reference(synthetic or 0, seed)
    logger.info("Reference trees: %d", len(reference))
    configs = _configs_within(reference)
    results = kd_study(
        reference,
        _find_scorer(scorer),
        configs,
        cutoff,
        random.Random(seed),
        flag_at=flag_at,
    )
    sys.stdout.write(study_table(results) + "\n")


app = App(name="kd-study")
app.default(run)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app()
