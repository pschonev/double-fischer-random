import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import msgspec
from cyclopts import App, Parameter

from dfrc_analysis.studies import depth as depth_study
from dfrc_analysis.studies import selfplay as selfplay_study
from dfrc_analysis.studies.pool import EngineSettings, default_workers
from dfrc_analysis.studies.s2 import S2_POSITIONS
from dfrc_analysis.studies.store import (
    RESULTS_DIR,
    StudyManifest,
    load_study,
    pack_parquet,
    read_records,
    results_path,
)

logger = logging.getLogger(__name__)

DEPTH_HASH_MB = 1024
SELFPLAY_HASH_MB = 64

app = App(name="studies", help="Run and report the sharpness validation studies.")


def today() -> str:
    """Current UTC date, ISO 8601."""
    return datetime.now(UTC).date().isoformat()


def is_depth_study(jsonl: Path) -> bool:
    """Depth records carry `ranks`, game records do not; reads the first stored line."""
    with jsonl.open("rb") as file:
        first = file.readline()
    if not first:
        raise ValueError(f"{jsonl} is empty")
    return "ranks" in msgspec.json.decode(first, type=dict)


def write_report(
    manifest: StudyManifest,
    results_dir: Path = RESULTS_DIR,
    s2_path: Path = S2_POSITIONS,
) -> Path:
    """Pack the raw results to Parquet and write <study>.md next to them."""
    jsonl = results_path(manifest.name, results_dir)
    if not jsonl.exists():
        raise FileNotFoundError(f"no results yet: {jsonl}")
    if is_depth_study(jsonl):
        pack_parquet(jsonl, depth_study.RECORD_SCHEMA)
        text = depth_study.depth_report(
            read_records(jsonl, depth_study.DepthRecord),
            manifest,
            today(),
        )
    else:
        pack_parquet(jsonl, selfplay_study.RECORD_SCHEMA)
        text = selfplay_study.load_selfplay_report(manifest, today(), results_dir, s2_path)
    report = jsonl.with_suffix(".md")
    report.write_text(text)
    logger.info("Wrote %s", report)
    return report


def depth(
    study: str,
    *,
    d40: depth_study.D40Scope = "subset",
    workers: int | None = None,
    hash_mb: Annotated[int, Parameter(name="--hash")] = DEPTH_HASH_MB,
    engine: str = "stockfish",
) -> None:
    """Run or resume a depth convergence study; depth 40 covers the cutoff band, or every id with --d40 all."""
    manifest = load_study(study)
    settings = EngineSettings(engine, workers or default_workers(), hash_mb)
    try:
        depth_study.run_depth(manifest, settings, d40)
    except KeyboardInterrupt:
        logger.warning("Interrupted; finished searches are kept, rerun to resume")
    write_report(manifest)


def selfplay(
    study: str,
    *,
    games: int = selfplay_study.DEFAULT_GAMES,
    strong_nodes: int = selfplay_study.STRONG_NODES,
    weak_nodes: int = selfplay_study.WEAK_NODES,
    workers: int | None = None,
    hash_mb: Annotated[int, Parameter(name="--hash")] = SELFPLAY_HASH_MB,
    engine: str = "stockfish",
) -> None:
    """Run or resume a self-play study: games per id and strength at fixed nodes per move."""
    manifest = load_study(study)
    settings = EngineSettings(engine, workers or default_workers(), hash_mb)
    config = selfplay_study.PlayConfig(strong_nodes, weak_nodes)
    try:
        selfplay_study.run_selfplay(manifest, settings, games, config)
    except KeyboardInterrupt:
        logger.warning("Interrupted; finished games are kept, rerun to resume")
    write_report(manifest)


def report(study: str) -> None:
    """Pack the stored results of a study to Parquet and write its Markdown report."""
    write_report(load_study(study))


for command in (depth, selfplay, report):
    app.command(command)
