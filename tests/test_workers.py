import asyncio
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import msgspec
import pytest
from rule_evaluator import RuleEvaluator

from dfrc_analysis.analysis.config import load_config
from dfrc_analysis.analysis.packing import (
    Part,
    find_parts,
    pack_chunk,
    packed_ids,
    read_part,
)
from dfrc_analysis.runs.execute import RunSettings
from dfrc_analysis.runs.github import claim_message, parse_claim_message
from dfrc_analysis.runs.manifest import RunManifest, manifest_path, write_manifest
from dfrc_analysis.runs.status import format_claims
from dfrc_analysis.runs.store import Claim, LocalStore, stale_claims
from dfrc_analysis.runs.validate import Change, ValidationError, validate_pr
from dfrc_analysis.runs.work import Worker, work
from dfrc_analysis.web.loader import load_trees

RUN = "r"
IDS = [518, 40279, 12345]
CREATED = "2026-12-16T00:00:00+00:00"
SETTINGS = RunSettings(mode="batch", threads=1, hash_size=16)
TABLES = ("nodes", "pv", "positions")


@dataclass(frozen=True)
class OtherEngine(RuleEvaluator):
    @property
    def name(self) -> str:
        return "other-engine"


def manifest_of(
    ids: list[int] | None = None,
    config_id: str = "XS",
    chunk_size: int = 2,
) -> RunManifest:
    return RunManifest(RUN, config_id, 0, CREATED, ids or list(IDS), chunk_size)


def store_with(tmp_path: Path, manifest: RunManifest, name: str = "store") -> LocalStore:
    runs_dir = tmp_path / name / "runs"
    runs_dir.mkdir(parents=True)
    write_manifest(manifest_path(runs_dir, manifest.name), manifest)
    return LocalStore(tmp_path / name, runs_dir)


def worker_for(
    store: LocalStore,
    worker_id: str,
    evaluator: RuleEvaluator | None = None,
) -> Worker:
    manifest = store.manifest(RUN)
    return Worker(
        manifest,
        load_config(manifest.config_id),
        store,
        evaluator or RuleEvaluator(spread=10),
        SETTINGS,
        worker_id,
    )


async def two_workers(store: LocalStore) -> tuple[list[int], list[int]]:
    return await asyncio.gather(
        work(worker_for(store, "a")),
        work(worker_for(store, "b")),
    )


def results_names(store: LocalStore) -> list[str]:
    return sorted(p.name for p in store.results_dir.iterdir())


# worker loop


def test_two_workers_never_take_the_same_chunk(tmp_path: Path) -> None:
    store = store_with(tmp_path, manifest_of())
    first, second = asyncio.run(two_workers(store))

    assert not set(first) & set(second)
    assert sorted(first + second) == [0, 1]
    assert packed_ids(store.results_dir, RUN) == set(IDS)
    assert not (store.root / "claims" / RUN).exists() or not list(
        (store.root / "claims" / RUN).iterdir(),
    )


def test_claimed_chunk_is_skipped(tmp_path: Path) -> None:
    store = store_with(tmp_path, manifest_of())
    assert store.claim(RUN, 0, "someone-else")
    assert not store.claim(RUN, 0, "me")

    assert asyncio.run(work(worker_for(store, "me"))) == [1]
    assert packed_ids(store.results_dir, RUN) == {12345}
    assert store.open_chunks(RUN, 2) == []


def test_worker_exits_when_everything_is_done(tmp_path: Path) -> None:
    store = store_with(tmp_path, manifest_of())
    evaluator = RuleEvaluator(spread=10)
    assert asyncio.run(work(worker_for(store, "a", evaluator))) == [0, 1]

    calls = len(evaluator.calls)
    before = {p.name: p.read_bytes() for p in store.results_dir.iterdir()}
    assert asyncio.run(work(worker_for(store, "a", evaluator))) == []
    assert len(evaluator.calls) == calls
    assert {p.name: p.read_bytes() for p in store.results_dir.iterdir()} == before


def test_published_chunks_are_named_by_chunk_and_recognised(tmp_path: Path) -> None:
    store = store_with(tmp_path, manifest_of())
    asyncio.run(work(worker_for(store, "a")))

    assert results_names(store) == sorted(
        f"{RUN}.chunk-{n:04d}.{table}.parquet" for n in (0, 1) for table in TABLES
    )
    parts = find_parts(store.results_dir, RUN)
    assert [(p.kind, p.number) for p in parts] == [("chunk", 0), ("chunk", 1)]
    assert set(read_part(parts[0])) == {518, 40279}
    assert set(read_part(parts[1])) == {12345}
    assert all(data.meta is not None for data in read_part(parts[0]).values())

    trees = load_trees(tmp_path / "analysis", store.results_dir)
    assert set(trees) == {f"{RUN}:{i}" for i in IDS}
    assert all(tree.moves_known and tree.root.children for tree in trees.values())


def test_claim_message_round_trip_and_staleness() -> None:
    worker, stamp = parse_claim_message(claim_message("host-1"))
    assert worker == "host-1"

    now = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
    fresh = Claim(RUN, 0, "a", now - timedelta(minutes=5))
    old = Claim(RUN, 1, "b", now - timedelta(minutes=90))
    assert stale_claims([fresh, old], now, timedelta(minutes=60)) == [old]
    text = format_claims([old, fresh], now)
    assert "claimed chunks: 2" in text
    assert text.index("chunk 0000") < text.index("chunk 0001")
    assert "90 min ago" in text
    assert stamp.tzinfo is not None


# validation


def chunk_changes(part: Part) -> list[Change]:
    return [Change("A", f"results/{p.name}") for p in part.files()]


def pr_with(tmp_path: Path, part: Part, name: str = "pr") -> Path:
    pr = tmp_path / name
    (pr / "results").mkdir(parents=True)
    for path in part.files():
        shutil.copyfile(path, pr / "results" / path.name)
    return pr


def base_with(tmp_path: Path, manifest: RunManifest) -> Path:
    base = tmp_path / "base"
    (base / "runs").mkdir(parents=True)
    (base / "results").mkdir()
    write_manifest(manifest_path(base / "runs", manifest.name), manifest)
    return base


def first_chunk(
    tmp_path: Path,
    engine: RuleEvaluator | None = None,
    manifest: RunManifest | None = None,
    name: str = "store",
) -> tuple[LocalStore, Part]:
    store = store_with(tmp_path, manifest or manifest_of(), name)
    asyncio.run(work(worker_for(store, "a", engine)))
    return store, find_parts(store.results_dir, RUN)[0]


def test_validator_accepts_a_correct_chunk(tmp_path: Path) -> None:
    _, part = first_chunk(tmp_path)
    base = base_with(tmp_path, manifest_of())
    validate_pr(chunk_changes(part), base, pr_with(tmp_path, part), "results/r/0000")


def test_validator_rejects_wrong_ids(tmp_path: Path) -> None:
    _, part = first_chunk(tmp_path)
    base = base_with(tmp_path, manifest_of([518, 12345, 40279]))
    with pytest.raises(ValidationError, match="ids differ"):
        validate_pr(chunk_changes(part), base, pr_with(tmp_path, part))


def test_validator_rejects_ids_already_in_existing_results(tmp_path: Path) -> None:
    _, part = first_chunk(tmp_path)
    base = base_with(tmp_path, manifest_of())
    for path in part.files():
        name = path.name.replace("chunk-0000", "part-01")
        shutil.copyfile(path, base / "results" / name)
    with pytest.raises(ValidationError, match="already present"):
        validate_pr(chunk_changes(part), base, pr_with(tmp_path, part))


def test_validator_rejects_modified_deleted_extra_or_missing_files(
    tmp_path: Path,
) -> None:
    _, part = first_chunk(tmp_path)
    base = base_with(tmp_path, manifest_of())
    pr = pr_with(tmp_path, part)
    added = chunk_changes(part)

    modified = [Change("M", added[0].path), *added[1:]]
    for bad in (
        modified,
        [*added, Change("A", "docs/notes.md")],
        [*added, Change("D", "results/r.chunk-0001.nodes.parquet")],
        added[:2],
        [*added, Change("A", "results/other.chunk-0000.nodes.parquet")],
    ):
        with pytest.raises(ValidationError):
            validate_pr(bad, base, pr)


def test_validator_rejects_wrong_branch_name(tmp_path: Path) -> None:
    _, part = first_chunk(tmp_path)
    base = base_with(tmp_path, manifest_of())
    with pytest.raises(ValidationError, match="branch"):
        validate_pr(
            chunk_changes(part),
            base,
            pr_with(tmp_path, part),
            "results/r/0001",
        )


def test_validator_rejects_engine_mismatch_with_existing_results(
    tmp_path: Path,
) -> None:
    _, part = first_chunk(tmp_path)
    _, other = first_chunk(
        tmp_path,
        OtherEngine(spread=10),
        manifest_of([1477], chunk_size=1),
        "other-store",
    )
    base = base_with(tmp_path, manifest_of())
    for path in other.files():
        name = path.name.replace("chunk-0000", "part-01")
        shutil.copyfile(path, base / "results" / name)
    with pytest.raises(ValidationError, match="engine"):
        validate_pr(chunk_changes(part), base, pr_with(tmp_path, part))


def test_validator_rejects_config_mismatch(tmp_path: Path) -> None:
    _, part = first_chunk(tmp_path)
    base = base_with(tmp_path, manifest_of(config_id="S2"))
    with pytest.raises(ValidationError, match="config"):
        validate_pr(chunk_changes(part), base, pr_with(tmp_path, part))


def forged(tmp_path: Path, part: Part, depth: int) -> Part:
    """The chunk of `part` with one move replaced by an illegal one, repacked."""
    data = read_part(part)
    node = data[518].analysis_tree
    for _ in range(depth - 1):
        node = node.children[0]
    node.children[0].move = "a1a1"
    run_dir = tmp_path / "forged" / RUN
    run_dir.mkdir(parents=True)
    for dfrc_id, item in data.items():
        (run_dir / f"{dfrc_id}.json").write_bytes(msgspec.json.encode(item))
    return pack_chunk(run_dir, tmp_path / "forged-out", 0, list(data))


@pytest.mark.parametrize("depth", [1, 2])
def test_validator_rejects_illegal_moves(tmp_path: Path, depth: int) -> None:
    _, part = first_chunk(tmp_path)
    bad = forged(tmp_path, part, depth)
    base = base_with(tmp_path, manifest_of())
    with pytest.raises(ValueError, match="illegal move"):
        validate_pr(chunk_changes(bad), base, pr_with(tmp_path, bad))
