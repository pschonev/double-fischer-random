"""Polite cached downloads and the ingest manifest shared by the TWIC and FIDE steps."""

import logging
import time
from pathlib import Path

import msgspec
import niquests as requests
from niquests.exceptions import RequestException

logger = logging.getLogger(__name__)

USER_AGENT = "dfrc-explorer"
TIMEOUT_SECONDS = 60
MAX_ATTEMPTS = 4
BACKOFF_BASE_SECONDS = 2.0
NOT_FOUND = 404
CACHE_DIR = Path("data/candidates")
MANIFEST_PATH = CACHE_DIR / "manifest.json"


class Manifest(msgspec.Struct, frozen=True):
    """State kept in git: which TWIC issues and which FIDE list month are cached."""

    twic_issues: tuple[int, ...] = ()
    fide_list: str | None = None


def load_manifest(path: Path = MANIFEST_PATH) -> Manifest:
    if not path.exists():
        return Manifest()
    return msgspec.json.decode(path.read_bytes(), type=Manifest)


def save_manifest(manifest: Manifest, path: Path = MANIFEST_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = msgspec.json.format(msgspec.json.encode(manifest), indent=2)
    path.write_bytes(encoded + b"\n")


def download_file(url: str, dest: Path) -> bool:
    """Download url to dest with retries and backoff; False on 404."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = requests.get(
                url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT_SECONDS,
            )
            if response.status_code == NOT_FOUND:
                logger.warning("Not found: %s", url)
                return False
            response.raise_for_status()
        except RequestException:
            if attempt == MAX_ATTEMPTS - 1:
                raise
            delay = BACKOFF_BASE_SECONDS**attempt
            logger.warning(
                "Download failed (attempt %d of %d), retrying in %.0fs: %s",
                attempt + 1,
                MAX_ATTEMPTS,
                delay,
                url,
            )
            time.sleep(delay)
            continue
        dest.write_bytes(response.content or b"")
        logger.info("Downloaded %s", url)
        return True
    raise RuntimeError(f"unreachable: {url}")
