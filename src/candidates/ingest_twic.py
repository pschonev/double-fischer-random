"""Download and cache weekly TWIC PGN zips, and read their PGN text."""

import logging
import time
import zipfile
from pathlib import Path

import msgspec
from cyclopts import App

from candidates.cache import (
    CACHE_DIR,
    MANIFEST_PATH,
    Manifest,
    download_file,
    load_manifest,
    save_manifest,
)

logger = logging.getLogger(__name__)

TWIC_URL = "https://theweekinchess.com/zips/twic{issue}g.zip"
TWIC_DIR = CACHE_DIR / "twic"
DEFAULT_ISSUE_COUNT = 156
PAUSE_SECONDS = 2.0


def issues_to_fetch(latest_issue: int, count: int, manifest: Manifest) -> list[int]:
    """The last `count` issue numbers up to latest_issue that are not cached yet."""
    cached = set(manifest.twic_issues)
    return [
        i for i in range(latest_issue - count + 1, latest_issue + 1) if i not in cached
    ]


def zip_path(issue: int, cache_dir: Path = TWIC_DIR) -> Path:
    return cache_dir / f"twic{issue}g.zip"


def ingest_twic(
    latest_issue: int,
    count: int = DEFAULT_ISSUE_COUNT,
    cache_dir: Path = TWIC_DIR,
    manifest_path: Path = MANIFEST_PATH,
) -> Manifest:
    """Fetch missing issues one at a time, recording each in the manifest as it lands."""
    manifest = load_manifest(manifest_path)
    for issue in issues_to_fetch(latest_issue, count, manifest):
        if not download_file(TWIC_URL.format(issue=issue), zip_path(issue, cache_dir)):
            continue
        issues = tuple(sorted({*manifest.twic_issues, issue}))
        manifest = msgspec.structs.replace(manifest, twic_issues=issues)
        save_manifest(manifest, manifest_path)
        time.sleep(PAUSE_SECONDS)
    return manifest


def read_pgn_text(path: Path) -> str:
    """Concatenated PGN text of a TWIC zip (Latin-1, as published)."""
    with zipfile.ZipFile(path) as archive:
        names = sorted(n for n in archive.namelist() if n.lower().endswith(".pgn"))
        return "\n\n".join(archive.read(n).decode("latin-1") for n in names)


def cached_pgn_texts(cache_dir: Path = TWIC_DIR) -> list[str]:
    return [read_pgn_text(p) for p in sorted(cache_dir.glob("twic*g.zip"))]


def run(latest_issue: int, count: int = DEFAULT_ISSUE_COUNT) -> None:
    """Fetch the last COUNT TWIC issues up to LATEST_ISSUE that are not cached yet."""
    manifest = ingest_twic(latest_issue, count)
    logger.info("Cached TWIC issues: %d", len(manifest.twic_issues))


app = App(name="candidates-ingest-twic")
app.default(run)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app()
