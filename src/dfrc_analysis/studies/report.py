import math
from collections.abc import Iterable, Sequence


def fmt(value: float | None, spec: str = ".0f") -> str:
    """Format a number; None and NaN become a dash."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return format(value, spec)


def percent(value: float | None) -> str:
    """A fraction as whole percent."""
    return fmt(None if value is None else value * 100)


def md_table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """A GitHub-flavoured Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]
    return "\n".join(lines) + "\n"
