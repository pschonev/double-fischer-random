import logging
from pathlib import Path

from dfrc_analysis.positions.siblings import sibling_group_of
from dfrc_analysis.runs.manifest import (
    DEFAULT_CHUNK_SIZE,
    RunManifest,
    manifest_path,
    manifested_ids,
    write_manifest,
)
from dfrc_analysis.runs.plan import STANDARD_ID, analysed_ids
from dfrc_analysis.runs.sampling import (
    DEFAULT_CANDIDATES,
    DEFAULT_MIX,
    Mix,
    Strategy,
    sample_ids,
)

logger = logging.getLogger(__name__)


def create_run(
    runs_dir: Path,
    analysis_dir: Path,
    name: str,
    config_id: str,
    count: int,
    seed: int,
    created: str,
    *,
    include_standard: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    note: str | None = None,
    strategy: Strategy = "diverse",
    mix: Mix = DEFAULT_MIX,
    siblings: bool = False,
    candidates: int = DEFAULT_CANDIDATES,
    packed_dir: Path | None = None,
) -> RunManifest:
    """Draw a new sample (never analysed or packed, never in another manifest) and write its manifest."""
    path = manifest_path(runs_dir, name)
    if path.exists():
        raise FileExistsError(path)
    excluded = analysed_ids(analysis_dir, packed_dir) | manifested_ids(runs_dir)
    lead = sibling_group_of(STANDARD_ID).members if siblings else (STANDARD_ID,)
    if include_standard and not excluded.isdisjoint(lead):
        logger.info(
            "Standard position %d is already analysed or planned; skipped",
            STANDARD_ID,
        )
    ids = sample_ids(
        count,
        seed,
        excluded,
        include_standard=include_standard,
        strategy=strategy,
        mix=mix,
        siblings=siblings,
        candidates=candidates,
    )
    manifest = RunManifest(
        name,
        config_id,
        seed,
        created,
        ids,
        chunk_size,
        note,
        strategy,
        list(mix),
        siblings,
    )
    runs_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(path, manifest)
    logger.info("Wrote %s", path)
    return manifest
