"""Coordination of remote workers: which chunks are open, who claimed one, where results go."""

import os
import shutil
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from dfrc_analysis.analysis.packing import chunk_label, chunk_numbers
from dfrc_analysis.runs.layout import RESULTS_DIR, RUNS_DIR
from dfrc_analysis.runs.manifest import RunManifest, load_manifest, manifest_path

CLAIMS_DIR = "claims"
RESULTS_BRANCH_PREFIX = "results"
TMP_SUFFIX = ".tmp"


@dataclass(frozen=True)
class Claim:
    """A worker's claim on one chunk and the time of its last heartbeat."""

    run: str
    chunk: int
    worker: str
    heartbeat: datetime


def claim_name(run: str, chunk: int) -> str:
    """Ref name of a claim, without the leading `refs/`."""
    return f"{CLAIMS_DIR}/{run}/{chunk_label(chunk)}"


def branch_name(run: str, chunk: int) -> str:
    """Branch (and PR head) that holds the results of a chunk."""
    return f"{RESULTS_BRANCH_PREFIX}/{run}/{chunk_label(chunk)}"


def parse_claim_ref(ref: str) -> tuple[str, int]:
    """(run, chunk) of a full claim ref such as `refs/claims/<run>/0003`."""
    run, _, label = ref.removeprefix(f"refs/{CLAIMS_DIR}/").rpartition("/")
    return run, int(label)


def stale_claims(
    claims: Sequence[Claim],
    now: datetime,
    max_age: timedelta,
) -> list[Claim]:
    """Claims whose last heartbeat is older than `max_age`."""
    return [c for c in claims if now - c.heartbeat > max_age]


class WorkStore(ABC):
    """Boundary where workers agree on who analyses which chunk and hand in results."""

    @abstractmethod
    def manifest(self, run: str) -> RunManifest:
        """The run's manifest."""

    @abstractmethod
    def open_chunks(self, run: str, n_chunks: int) -> list[int]:
        """Chunks with neither a claim nor a result, in order."""

    @abstractmethod
    def claim(self, run: str, chunk: int, worker_id: str) -> bool:
        """Atomically claim a chunk; False if somebody else holds it."""

    @abstractmethod
    def heartbeat(self, run: str, chunk: int) -> None:
        """Show that the claim holder is alive."""

    @abstractmethod
    def publish(self, run: str, chunk: int, files: Sequence[Path], note: str) -> str:
        """Hand in the chunk's result files; return where they went (a URL or path)."""

    @abstractmethod
    def release(self, run: str, chunk: int) -> None:
        """Drop the claim: after publishing, or to give the chunk up so another worker can take it."""


@dataclass(frozen=True)
class LocalStore(WorkStore):
    """Directory-based store: claims are files made with exclusive create, results are copied in."""

    root: Path
    runs_dir: Path = RUNS_DIR

    @property
    def results_dir(self) -> Path:
        return self.root / RESULTS_DIR.name

    def _claim_path(self, run: str, chunk: int) -> Path:
        return self.root / claim_name(run, chunk)

    def manifest(self, run: str) -> RunManifest:
        return load_manifest(manifest_path(self.runs_dir, run))

    def open_chunks(self, run: str, n_chunks: int) -> list[int]:
        done = chunk_numbers((p.name for p in self.results_dir.glob("*")), run)
        return [
            c
            for c in range(n_chunks)
            if c not in done and not self._claim_path(run, c).exists()
        ]

    def claim(self, run: str, chunk: int, worker_id: str) -> bool:
        path = self._claim_path(run, chunk)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x", encoding="utf-8") as f:
                f.write(worker_id)
        except FileExistsError:
            return False
        return True

    def heartbeat(self, run: str, chunk: int) -> None:
        os.utime(self._claim_path(run, chunk))

    def publish(self, run: str, chunk: int, files: Sequence[Path], note: str) -> str:
        self.results_dir.mkdir(parents=True, exist_ok=True)
        for source in files:
            target = self.results_dir / source.name
            if target.exists():
                raise FileExistsError(target)
            tmp = target.with_name(target.name + TMP_SUFFIX)
            shutil.copyfile(source, tmp)
            tmp.rename(target)
        return str(self.results_dir)

    def release(self, run: str, chunk: int) -> None:
        self._claim_path(run, chunk).unlink(missing_ok=True)
