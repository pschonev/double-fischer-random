"""Download and cache the monthly FIDE standard rating list and read player metadata."""

import logging
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from io import BytesIO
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

FIDE_URL = "https://ratings.fide.com/download/standard_rating_list_xml.zip"
FIDE_DIR = CACHE_DIR / "fide"


@dataclass(frozen=True)
class FidePlayer:
    fide_id: str
    name: str
    fed: str
    title: str
    rating: int


def list_path(month: str, cache_dir: Path = FIDE_DIR) -> Path:
    return cache_dir / f"standard_{month}.zip"


def ingest_fide(
    month: str,
    cache_dir: Path = FIDE_DIR,
    manifest_path: Path = MANIFEST_PATH,
) -> Manifest:
    """Fetch the current list once per month (YYYY-MM); no-op if already cached."""
    manifest = load_manifest(manifest_path)
    if manifest.fide_list == month and list_path(month, cache_dir).exists():
        return manifest
    if not download_file(FIDE_URL, list_path(month, cache_dir)):
        raise RuntimeError(f"FIDE list not available: {FIDE_URL}")
    manifest = msgspec.structs.replace(manifest, fide_list=month)
    save_manifest(manifest, manifest_path)
    return manifest


def parse_players(xml_bytes: bytes) -> dict[str, FidePlayer]:
    """Players with a standard rating, keyed by FIDE id; unrated entries are skipped.

    The XML comes from FIDE's official download over HTTPS and is only parsed after
    being cached locally; defusedxml is not a project dependency, so the stdlib
    parser is used on that trusted source.
    """
    players: dict[str, FidePlayer] = {}
    for _, element in ET.iterparse(BytesIO(xml_bytes), events=("end",)):  # noqa: S314
        if element.tag != "player":
            continue
        rating = (element.findtext("rating") or "").strip()
        fide_id = (element.findtext("fideid") or "").strip()
        if rating.isdigit() and fide_id.isdigit():
            players[fide_id] = FidePlayer(
                fide_id=fide_id,
                name=(element.findtext("name") or "").strip(),
                fed=(element.findtext("country") or "").strip(),
                title=(element.findtext("title") or "").strip(),
                rating=int(rating),
            )
        element.clear()
    return players


def read_players(path: Path) -> dict[str, FidePlayer]:
    """Players from a cached FIDE rating-list zip."""
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".xml"))
        return parse_players(archive.read(name))


def run(month: str) -> None:
    """Fetch the FIDE standard rating list for MONTH (YYYY-MM) unless cached."""
    ingest_fide(month)
    logger.info("FIDE list %s cached", month)


app = App(name="candidates-ingest-fide")
app.default(run)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app()
