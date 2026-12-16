"""Checks that a result pull request adds exactly one correct chunk and touches nothing else."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import msgspec
import polars as pl

from dfrc_analysis.analysis.config import load_config
from dfrc_analysis.analysis.packing import (
    NODES_SCHEMA,
    POSITIONS_SCHEMA,
    PV_SCHEMA,
    Part,
    find_parts,
    packed_ids,
    part_files,
    part_ids,
    read_part,
)
from dfrc_analysis.analysis.results import AnalysisData, AnalysisMeta
from dfrc_analysis.positions.positions import dfrc_to_chess960_uids
from dfrc_analysis.runs.layout import RESULTS_DIR, RUNS_DIR
from dfrc_analysis.runs.manifest import RunManifest, load_manifest, manifest_path
from dfrc_analysis.runs.plan import chunk_slice
from dfrc_analysis.runs.store import branch_name
from dfrc_analysis.web.loader import tree_from_data

CHUNK_FILE = re.compile(
    r"(?P<run>.+)\.chunk-(?P<chunk>\d{4,})\.(?P<table>nodes|pv|positions)\.parquet",
)
TABLES = {"nodes", "pv", "positions"}
ADDED = "A"


class ValidationError(ValueError):
    """A result pull request breaks a rule."""


@dataclass(frozen=True)
class Change:
    """One changed path of a pull request, with its `git diff --name-status` letter."""

    status: str
    path: str


def parse_change(text: str) -> Change:
    """Change from `STATUS:path`, e.g. `A:results/r.chunk-0001.nodes.parquet`."""
    status, _, path = text.partition(":")
    return Change(status, path)


def changed_chunk(changes: Sequence[Change]) -> tuple[str, int]:
    """(run, chunk) when `changes` are exactly the three added files of one chunk; raise ValidationError otherwise."""
    chunks: set[tuple[str, int]] = set()
    tables: list[str] = []
    for change in changes:
        path = PurePosixPath(change.path)
        match = CHUNK_FILE.fullmatch(path.name)
        if (
            change.status != ADDED
            or path.parent != PurePosixPath(RESULTS_DIR.name)
            or match is None
        ):
            raise ValidationError(
                f"only added result chunk files are allowed, got {change.status} {change.path}",
            )
        chunks.add((match["run"], int(match["chunk"])))
        tables.append(match["table"])
    if len(chunks) != 1:
        raise ValidationError(f"expected files of exactly one chunk, got {sorted(chunks)}")
    if sorted(tables) != sorted(TABLES):
        raise ValidationError(f"expected one file per table {sorted(TABLES)}, got {sorted(tables)}")
    return next(iter(chunks))


def check_tables(part: Part, ids: Sequence[int]) -> None:
    """Raise ValidationError unless every file has exactly the packing schema and only holds rows of `ids`."""
    expected = (
        (part.nodes, NODES_SCHEMA, True),
        (part.pv, PV_SCHEMA, False),
        (part.positions, POSITIONS_SCHEMA, True),
    )
    for path, schema, every_id in expected:
        if dict(pl.read_parquet_schema(path)) != schema:
            raise ValidationError(f"{path.name}: schema differs from the packing schema")
        found = set(pl.read_parquet(path, columns=["dfrc_id"])["dfrc_id"].to_list())
        if not found <= set(ids) or (every_id and found != set(ids)):
            raise ValidationError(f"{path.name}: position ids differ from the chunk's ids")


def existing_engines(results_dir: Path, run: str) -> set[str]:
    """Engine names recorded in the existing parts and chunks of `run`."""
    engines: set[str] = set()
    for part in find_parts(results_dir, run):
        for meta in pl.read_parquet(part.positions, columns=["meta"])["meta"]:
            if meta is not None:
                engines.add(msgspec.json.decode(meta, type=AnalysisMeta).engine)
    return engines


def check_data(
    data: Mapping[int, AnalysisData],
    manifest: RunManifest,
    known_engines: set[str],
) -> None:
    """Raise ValidationError unless meta, params and engine match the manifest and the run's existing results."""
    config = load_config(manifest.config_id)
    engines: set[str] = set()
    for dfrc_id, item in data.items():
        if item.meta is None:
            raise ValidationError(f"{dfrc_id}: meta is missing")
        if item.meta.config != config:
            raise ValidationError(
                f"{dfrc_id}: config differs from {manifest.config_id} in analysis_configs.toml",
            )
        params = item.params
        if params.cfg_id != manifest.config_id:
            raise ValidationError(f"{dfrc_id}: cfg_id {params.cfg_id!r} is not {manifest.config_id!r}")
        if dfrc_to_chess960_uids(dfrc_id) != (params.white_id, params.black_id):
            raise ValidationError(f"{dfrc_id}: white/black ids do not match the DFRC id")
        engines.add(item.meta.engine)
    if len(engines) != 1:
        raise ValidationError(f"expected one engine in the chunk, got {sorted(engines)}")
    if known_engines and known_engines != engines:
        raise ValidationError(
            f"engine {sorted(engines)} differs from the run's existing {sorted(known_engines)}",
        )


def check_replay(data: Mapping[int, AnalysisData], run: str) -> None:
    """Raise ValueError unless every move of every tree is legal from the DFRC start board."""
    for dfrc_id, item in data.items():
        tree = tree_from_data(item, f"{run}:{dfrc_id}", f"{run} id {dfrc_id}")
        if not tree.moves_known:
            raise ValidationError(f"{dfrc_id}: illegal move at depth 1")


def validate_pr(
    changes: Sequence[Change],
    base_dir: Path,
    pr_dir: Path,
    branch: str | None = None,
) -> None:
    """Check a result PR; `base_dir` is a trusted checkout of main, `pr_dir` the PR's files (read as data only).

    `branch` is the PR's head branch, which must name the chunk. Raise ValueError
    (ValidationError for rule violations) on the first problem.
    """
    run, chunk = changed_chunk(changes)
    if branch is not None and branch != branch_name(run, chunk):
        raise ValidationError(f"branch {branch!r} does not name chunk {chunk} of {run}")
    manifest = load_manifest(manifest_path(base_dir / RUNS_DIR.name, run))
    expected = chunk_slice(manifest.ids, manifest.chunk_size, chunk)
    part = part_files(pr_dir / RESULTS_DIR.name, run, chunk, kind="chunk")
    if not part.positions.is_file() or not part.nodes.is_file() or not part.pv.is_file():
        raise ValidationError(f"chunk {chunk}: files are missing in {pr_dir}")
    ids = part_ids(part)
    if sorted(ids) != sorted(expected):
        raise ValidationError(f"ids differ from chunk {chunk} of the manifest")
    check_tables(part, ids)
    existing = base_dir / RESULTS_DIR.name
    taken = sorted(packed_ids(existing) & set(ids))
    if taken:
        raise ValidationError(f"ids already present in existing results: {taken}")
    data = read_part(part)
    check_data(data, manifest, existing_engines(existing, run))
    check_replay(data, run)
