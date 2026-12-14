import sys
from collections.abc import Sequence

from dfrc_analysis.sharpness.criteria import (
    CRITERIA,
    Criterion,
    CriterionResult,
    Scorer,
    default_scorers,
)

PASSED_MARK = "✅"
FAIL_MARK = "❌"
REPORT_MARK = "—"


def format_cell(result: CriterionResult) -> str:
    """Value plus a pass, fail or report mark."""
    if result.passed is None:
        mark = REPORT_MARK
    else:
        mark = PASSED_MARK if result.passed else FAIL_MARK
    return f"{result.value:.3f} {mark}"


def scorecard_table(
    criteria: Sequence[Criterion],
    scorers: Sequence[Scorer],
) -> str:
    """Markdown table: one row per criterion, one column per scorer."""
    header = ["ID", "Criterion", "Target", *(scorer.name for scorer in scorers)]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for criterion in criteria:
        cells = [format_cell(criterion.evaluate(scorer)) for scorer in scorers]
        row = [criterion.id, criterion.title, criterion.target, *cells]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    sys.stdout.write(scorecard_table(CRITERIA, default_scorers()) + "\n")


if __name__ == "__main__":
    main()
