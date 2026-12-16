import asyncio
import logging
import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

import chess.engine
import uvloop
from cyclopts import App, Parameter
from niquests.exceptions import RequestException
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from dfrc_analysis.analysis.analyzer import open_evaluator, subtree_nodes
from dfrc_analysis.analysis.config import AnalysisConfig, load_config, load_configs
from dfrc_analysis.analysis.engine import Evaluator
from dfrc_analysis.analysis.packing import delete_packed_json, pack_run
from dfrc_analysis.analysis.results import AnalysisMode, PositionAnalysis
from dfrc_analysis.positions.siblings import count_symmetry_types, group_id
from dfrc_analysis.runs.create import create_run
from dfrc_analysis.runs.execute import (
    RunHooks,
    RunSettings,
    SavedPosition,
    analyse_run,
)
from dfrc_analysis.runs.github import (
    cleanup_stale_claims,
    github_store_from_env,
    optional_github_store,
)
from dfrc_analysis.runs.layout import ANALYSIS_DIR, RESULTS_DIR, RUNS_DIR, utc_now
from dfrc_analysis.runs.manifest import (
    DEFAULT_CHUNK_SIZE,
    RunManifest,
    load_manifest,
    manifest_path,
)
from dfrc_analysis.runs.plan import done_ids
from dfrc_analysis.runs.sampling import (
    DEFAULT_CANDIDATES,
    Strategy,
    parse_mix,
)
from dfrc_analysis.runs.status import (
    format_claims,
    format_status,
    format_type_counts,
    run_status,
)
from dfrc_analysis.runs.store import LocalStore, WorkStore
from dfrc_analysis.runs.validate import parse_change, validate_pr
from dfrc_analysis.runs.work import Worker
from dfrc_analysis.runs.work import work as work_chunks

logger = logging.getLogger(__name__)

DEFAULT_HASH_MB = 2048
RESERVED_CPUS = 2
SHOWN_IDS = 8

app = App(name="runs", help="Create, resume and inspect analysis runs.")


def format_eval(evaluation: PositionAnalysis) -> str:
    """Root evaluation as text: centipawns or mate distance."""
    if evaluation.mate is not None:
        return f"#{evaluation.mate}"
    return "n/a" if evaluation.cpl is None else f"{evaluation.cpl:+d}cp"


@contextmanager
def keep_awake() -> Iterator[None]:
    """On macOS, stop idle sleep for the duration of the block."""
    if sys.platform != "darwin":
        yield
        return
    process = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])  # noqa: S603, S607
    try:
        yield
    finally:
        process.terminate()
        process.wait()


async def close_quietly(evaluator: Evaluator) -> None:
    """Close the engines; a Ctrl-C may have terminated them already."""
    try:
        await evaluator.close()
    except chess.engine.EngineError:
        logger.warning("Engine was already terminated")


def progress_hooks(
    cfg: AnalysisConfig,
    positions: tqdm,
    nodes: tqdm,
) -> RunHooks:
    """Hooks that drive the two progress bars and log each saved position."""
    chunk_start = time.monotonic()

    def chunk_started(size: int) -> None:
        nonlocal chunk_start
        chunk_start = time.monotonic()
        nodes.reset(total=subtree_nodes(cfg, 0) * size)

    def position_saved(saved: SavedPosition) -> None:
        positions.update(1)
        logger.info(
            "position %d: root %s, %d nodes, chunk elapsed %.0fs",
            saved.dfrc_id,
            format_eval(saved.root),
            saved.nodes,
            time.monotonic() - chunk_start,
        )

    return RunHooks(chunk_started, nodes.update, position_saved)


async def run_manifest(
    manifest: RunManifest,
    cfg: AnalysisConfig,
    settings: RunSettings,
    engine_path: str,
    results_dir: Path,
) -> None:
    """Open the engines once and analyse the missing positions of the manifest."""
    already = len(done_ids(results_dir, RESULTS_DIR) & set(manifest.ids))
    evaluator = await open_evaluator(
        settings.mode,
        engine_path,
        settings.threads,
        settings.hash_size,
    )
    try:
        with (
            tqdm(
                total=len(manifest.ids),
                initial=already,
                desc=manifest.name,
                unit="pos",
            ) as positions,
            tqdm(total=1, unit="node", leave=False) as nodes,
        ):
            saved = await analyse_run(
                manifest,
                cfg,
                evaluator,
                settings,
                results_dir,
                utc_now,
                progress_hooks(cfg, positions, nodes),
                RESULTS_DIR,
            )
    finally:
        await close_quietly(evaluator)
    logger.info("Saved %d new positions to %s", len(saved), results_dir)


def create(
    name: str,
    *,
    config: str,
    sample: int,
    seed: int,
    include_standard: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    note: str | None = None,
    strategy: Strategy = "diverse",
    mix: str = "25,25,50",
    siblings: bool = False,
    candidates: int = DEFAULT_CANDIDATES,
) -> None:
    """Draw a new sample of unanalysed positions and write runs/<name>.toml.

    --sample counts positions, or sibling groups with --siblings. --mix is the percent
    of mirrored, flipped and asymmetric positions (with --siblings: small groups
    from mirrored+flipped, large groups from asymmetric). --candidates is the
    random pool size for the diverse strategy.
    """
    if config not in load_configs():
        raise ValueError(f"unknown config {config!r}; known: {sorted(load_configs())}")
    manifest = create_run(
        RUNS_DIR,
        ANALYSIS_DIR,
        name,
        config,
        sample,
        seed,
        utc_now(),
        include_standard=include_standard,
        chunk_size=chunk_size,
        note=note,
        strategy=strategy,
        mix=parse_mix(mix),
        siblings=siblings,
        candidates=candidates,
        packed_dir=RESULTS_DIR,
    )
    shown = ", ".join(map(str, manifest.ids[:SHOWN_IDS]))
    sys.stdout.write(
        f"created {manifest_path(RUNS_DIR, name)}: {len(manifest.ids)} positions, "
        f"config {config}, seed {seed}, chunks of {chunk_size}, strategy {strategy}\n"
        f"types: {format_type_counts(count_symmetry_types(manifest.ids))}\n",
    )
    if siblings:
        groups = len({group_id(i) for i in manifest.ids})
        sys.stdout.write(f"sibling groups: {groups}\n")
    sys.stdout.write(f"first ids: {shown}\n")


def start(
    name: str,
    *,
    threads: int | None = None,
    hash_mb: Annotated[int, Parameter(name="--hash")] = DEFAULT_HASH_MB,
    mode: AnalysisMode = "batch",
    engine: str = "stockfish",
    verbose: bool = False,
) -> None:
    """Start or resume a run: positions with a result file are skipped."""
    manifest = load_manifest(manifest_path(RUNS_DIR, name))
    settings = RunSettings(
        mode,
        threads or max(1, (os.process_cpu_count() or 1) - RESERVED_CPUS),
        hash_mb,
    )
    logging.getLogger("chess.engine").setLevel(
        logging.DEBUG if verbose else logging.WARNING,
    )
    results_dir = ANALYSIS_DIR / name
    logger.info(
        "Run %s: %d positions, config %s, %s mode, %d threads, %d MB hash",
        name,
        len(manifest.ids),
        manifest.config_id,
        settings.mode,
        settings.threads,
        settings.hash_size,
    )
    with keep_awake(), logging_redirect_tqdm():
        try:
            asyncio.run(
                run_manifest(
                    manifest,
                    load_config(manifest.config_id),
                    settings,
                    engine,
                    results_dir,
                ),
                loop_factory=uvloop.new_event_loop,
            )
        except KeyboardInterrupt:
            logger.warning("Interrupted; finished positions are kept, rerun to resume")


def status(name: str) -> None:
    """Show progress of a run and its five sharpest finished positions."""
    manifest = load_manifest(manifest_path(RUNS_DIR, name))
    sys.stdout.write(
        format_status(run_status(manifest, ANALYSIS_DIR / name, RESULTS_DIR)),
    )
    store = optional_github_store()
    if store is None:
        return
    try:
        claims = store.list_claims(name)
    except RequestException:
        logger.warning("Could not read the claims from GitHub", exc_info=True)
        return
    sys.stdout.write(format_claims(claims, datetime.now(UTC)))


def pack_one(run_dir: Path, results_dir: Path, *, delete_json: bool) -> None:
    """Pack one run directory, log the summary, and optionally delete its packed JSON."""
    packed = pack_run(run_dir, results_dir)
    if packed.part is None:
        logger.info("%s: nothing new to pack", run_dir.name)
    else:
        sizes = ", ".join(
            f"{path.name.removeprefix(run_dir.name + '.')} {path.stat().st_size} B"
            for path in packed.part.files()
        )
        logger.info(
            "%s: packed %d positions into part %02d (%s)",
            run_dir.name,
            len(packed.dfrc_ids),
            packed.part.number,
            sizes,
        )
    if delete_json:
        deleted = delete_packed_json(run_dir, results_dir)
        logger.info("%s: deleted %d packed JSON files", run_dir.name, len(deleted))


def pack(
    name: str | None = None,
    *,
    delete_json: bool = False,
    analysis_dir: Path = ANALYSIS_DIR,
    results_dir: Path = RESULTS_DIR,
    all_runs: Annotated[bool, Parameter(name="--all")] = False,
) -> None:
    """Pack the result JSONs of a run (or --all runs) into a new immutable Parquet part.

    The part is verified by reading it back; --delete-json then removes the JSON
    files whose packed copy is identical.
    """
    if (name is None) != all_runs:
        raise ValueError("pass exactly one of a run name and --all")
    if name is not None:
        run_dirs = [analysis_dir / name]
    else:
        run_dirs = sorted(p for p in analysis_dir.iterdir() if p.is_dir())
    for run_dir in run_dirs:
        pack_one(run_dir, results_dir, delete_json=delete_json)


async def run_worker(
    store: WorkStore,
    run: str,
    settings: RunSettings,
    engine_path: str,
) -> list[int]:
    """Open the engines once and work chunks of `run` until none is open."""
    manifest = store.manifest(run)
    evaluator = await open_evaluator(
        settings.mode,
        engine_path,
        settings.threads,
        settings.hash_size,
    )
    worker_id = f"{socket.gethostname().replace(' ', '-')}-{os.getpid()}"
    try:
        return await work_chunks(
            Worker(
                manifest,
                load_config(manifest.config_id),
                store,
                evaluator,
                settings,
                worker_id,
            ),
        )
    finally:
        await close_quietly(evaluator)


def work(
    name: str,
    *,
    threads: int | None = None,
    hash_mb: Annotated[int, Parameter(name="--hash")] = DEFAULT_HASH_MB,
    engine: str = "stockfish",
    local: Path | None = None,
) -> None:
    """Analyse open chunks of a run until none is left; hand results in via GitHub (env GITHUB_TOKEN, REPO) or, with --local, into DIR/results."""
    store = LocalStore(local) if local else github_store_from_env()
    settings = RunSettings("batch", threads or os.process_cpu_count() or 1, hash_mb)
    logger.info(
        "Worker for %s: %d threads, %d MB hash",
        name,
        settings.threads,
        settings.hash_size,
    )
    asyncio.run(
        run_worker(store, name, settings, engine),
        loop_factory=uvloop.new_event_loop,
    )


def validate_results(
    *changes: str,
    base: Path = Path(),
    pr: Path = Path(),
    branch: str | None = None,
) -> None:
    """Check a result PR given as `STATUS:path` changes (git diff --name-status, tab replaced by ':').

    --base is a trusted checkout of main, --pr the checkout with the PR's files.
    """
    validate_pr([parse_change(c) for c in changes], base, pr, branch)
    logger.info("Result PR is valid")


def cleanup_claims(*, max_age_minutes: int) -> None:
    """Delete claims without a heartbeat for --max-age-minutes, unless their chunk has an open result PR."""
    deleted = cleanup_stale_claims(
        github_store_from_env(),
        timedelta(minutes=max_age_minutes),
    )
    logger.info("Deleted %d stale claims", len(deleted))


for command in (create, start, status, pack, work, validate_results, cleanup_claims):
    app.command(command)
