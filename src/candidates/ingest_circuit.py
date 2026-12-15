"""Download the FIDE Circuit leaderboard and read circuit points per FIDE id."""

import logging
import re
from pathlib import Path

from cyclopts import App

from candidates.cache import CACHE_DIR, download_file

logger = logging.getLogger(__name__)

CIRCUIT_URL = "https://data.fide.com/a_circuit{year}.php"
CIRCUIT_DIR = CACHE_DIR / "circuit"
PLAYER_ROW = re.compile(
    r"<tr class=\"header\".*?ratings\.fide\.com/profile/(\d+).*?"
    r"(?:<td[^>]*>.*?</td>\s*){2}<td[^>]*>\s*([\d.]+)\s*</td>",
    re.DOTALL,
)


def circuit_path(year: int, cache_dir: Path = CIRCUIT_DIR) -> Path:
    return cache_dir / f"circuit_{year}.html"


def parse_points(page: str) -> dict[str, float]:
    """Circuit points per FIDE id from the leaderboard's player rows."""
    return {fide_id: float(points) for fide_id, points in PLAYER_ROW.findall(page)}


def read_points(path: Path) -> dict[str, float]:
    return parse_points(path.read_text(encoding="utf-8", errors="replace"))


def run(year: int) -> None:
    """Download the FIDE Circuit leaderboard for YEAR (refreshed on every run)."""
    if not download_file(CIRCUIT_URL.format(year=year), circuit_path(year)):
        raise RuntimeError(f"FIDE Circuit {year} not available")
    logger.info(
        "FIDE Circuit %d: %d players", year, len(read_points(circuit_path(year))),
    )


app = App(name="candidates-ingest-circuit")
app.default(run)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app()
