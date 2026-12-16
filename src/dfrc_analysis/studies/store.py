import logging
import tomllib
from collections.abc import Iterable, Set
from pathlib import Path

import msgspec
import polars as pl

logger = logging.getLogger(__name__)

STUDIES_DIR = Path("studies")
RESULTS_DIR = STUDIES_DIR / "results"
PARQUET_LEVEL = 19


class StudyManifest(msgspec.Struct, frozen=True):
    """A study definition: the DFRC ids to analyse."""

    name: str
    note: str
    ids: tuple[int, ...]


def load_study(study: str, studies_dir: Path = STUDIES_DIR) -> StudyManifest:
    """Read studies/<study>.toml; the file's name field must match."""
    manifest = msgspec.convert(
        tomllib.loads((studies_dir / f"{study}.toml").read_text()),
        StudyManifest,
    )
    if manifest.name != study:
        raise ValueError(f"study file {study}.toml names itself {manifest.name!r}")
    return manifest


def results_path(study: str, results_dir: Path = RESULTS_DIR) -> Path:
    """Append-only JSON Lines result file of a study."""
    return results_dir / f"{study}.jsonl"


def append_record(path: Path, record: msgspec.Struct) -> None:
    """Append one record as a JSON line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as file:
        file.write(msgspec.json.encode(record) + b"\n")


def read_records[R](path: Path, record_type: type[R]) -> list[R]:
    """All records of a result file; a missing file is an empty study."""
    if not path.exists():
        return []
    return [
        msgspec.json.decode(line, type=record_type)
        for line in path.read_bytes().splitlines()
        if line
    ]


def pending[J](jobs: Iterable[J], done: Set[J]) -> list[J]:
    """Jobs without a stored result, in their original order."""
    return [job for job in jobs if job not in done]


def pack_parquet(jsonl: Path, schema: pl.Schema | dict) -> Path | None:
    """Write <study>.parquet (zstd) next to the JSON Lines file; None if there are no results."""
    if not jsonl.exists() or jsonl.stat().st_size == 0:
        return None
    parquet = jsonl.with_suffix(".parquet")
    frame = pl.read_ndjson(jsonl, schema=schema)
    frame.write_parquet(parquet, compression="zstd", compression_level=PARQUET_LEVEL)
    logger.info("Packed %d results into %s", frame.height, parquet)
    return parquet
