"""Remote worker loop: claim a chunk, analyse it, pack it, hand it in, repeat until none is open."""

import asyncio
import logging
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import msgspec

from dfrc_analysis.analysis.config import AnalysisConfig
from dfrc_analysis.analysis.engine import Evaluator
from dfrc_analysis.analysis.packing import chunk_label, pack_chunk
from dfrc_analysis.runs.execute import RunSettings, analyse_run
from dfrc_analysis.runs.layout import utc_now
from dfrc_analysis.runs.manifest import RunManifest
from dfrc_analysis.runs.plan import chunk_slice, plan_chunks
from dfrc_analysis.runs.store import WorkStore

logger = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 300


@dataclass(frozen=True)
class Worker:
    """Everything one worker needs; `worker_id` must not contain spaces."""

    manifest: RunManifest
    cfg: AnalysisConfig
    store: WorkStore
    evaluator: Evaluator
    settings: RunSettings
    worker_id: str
    heartbeat_seconds: float = HEARTBEAT_SECONDS


async def keep_claim_alive(worker: Worker, chunk: int) -> None:
    """Send a heartbeat every `heartbeat_seconds` until cancelled; a failed beat is logged, not fatal."""
    while True:
        await asyncio.sleep(worker.heartbeat_seconds)
        try:
            await asyncio.to_thread(
                worker.store.heartbeat,
                worker.manifest.name,
                chunk,
            )
        except OSError:
            logger.exception("Heartbeat for chunk %s failed", chunk_label(chunk))


def claim_next(worker: Worker, n_chunks: int) -> int | None:
    """Claim the first open chunk that nobody else wins first; None when no chunk is open."""
    run = worker.manifest.name
    for chunk in worker.store.open_chunks(run, n_chunks):
        if worker.store.claim(run, chunk, worker.worker_id):
            return chunk
    return None


async def analyse_and_publish(worker: Worker, chunk: int, ids: list[int]) -> str:
    """Analyse exactly `ids` into a temporary directory, pack them as a chunk and publish it."""
    manifest = worker.manifest
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / manifest.name
        await analyse_run(
            msgspec.structs.replace(manifest, ids=ids),
            worker.cfg,
            worker.evaluator,
            worker.settings,
            run_dir,
            utc_now,
        )
        part = pack_chunk(run_dir, Path(tmp) / "out", chunk, ids)
        note = (
            f"worker: {worker.worker_id}\n"
            f"engine: {worker.evaluator.name}\n"
            f"config: {manifest.config_id}\n"
            f"ids: {len(ids)} positions, {ids[0]} to {ids[-1]} in manifest order"
        )
        return worker.store.publish(manifest.name, chunk, list(part.files()), note)


async def work_chunk(worker: Worker, chunk: int) -> None:
    """Analyse and publish one claimed chunk; the claim is dropped afterwards, also on failure."""
    run = worker.manifest.name
    ids = chunk_slice(worker.manifest.ids, worker.manifest.chunk_size, chunk)
    started = time.monotonic()
    beat = asyncio.create_task(keep_claim_alive(worker, chunk))
    try:
        where = await analyse_and_publish(worker, chunk, ids)
    finally:
        beat.cancel()
        worker.store.release(run, chunk)
    logger.info(
        "%s chunk %s: %d positions in %.0fs -> %s",
        run,
        chunk_label(chunk),
        len(ids),
        time.monotonic() - started,
        where,
    )


async def work(worker: Worker) -> list[int]:
    """Work chunks until none is open; return the chunks this worker finished."""
    n_chunks = len(plan_chunks(worker.manifest.ids, worker.manifest.chunk_size))
    finished: list[int] = []
    while (chunk := claim_next(worker, n_chunks)) is not None:
        await work_chunk(worker, chunk)
        finished.append(chunk)
    logger.info("No open chunk left; finished %d chunks", len(finished))
    return finished
