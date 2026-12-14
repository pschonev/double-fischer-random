import asyncio
from pathlib import Path

import msgspec
import pytest
from fastapi.testclient import TestClient
from rule_evaluator import RuleEvaluator

from dfrc_analysis.analysis.config import AnalysisConfig
from dfrc_analysis.analysis.results import (
    AnalysisData,
    AnalysisMeta,
    AnalysisParams,
    PositionAnalysis,
    PositionNode,
)
from dfrc_analysis.positions.positions import (
    build_dfrc_board,
    chess960_to_dfrc_uid,
    dfrc_to_chess960_uids,
)
from dfrc_analysis.positions.siblings import (
    OPERATION_CODES,
    count_symmetry_types,
    members_in_code_order,
    sibling_group_of,
)
from dfrc_analysis.runs.create import create_run
from dfrc_analysis.runs.execute import RunSettings, analyse_run, save_position
from dfrc_analysis.runs.layout import dfrc_id_of
from dfrc_analysis.runs.legacy import apply_moves, plan_migration
from dfrc_analysis.runs.manifest import (
    RunManifest,
    load_manifest,
    manifest_path,
    manifested_ids,
    write_manifest,
)
from dfrc_analysis.runs.plan import (
    STANDARD_ID,
    TOTAL_POSITIONS,
    pending_ids,
    plan_chunks,
)
from dfrc_analysis.runs.sampling import parse_mix, sample_ids, type_quotas
from dfrc_analysis.runs.status import format_status, run_status
from dfrc_analysis.web.app import create_app
from dfrc_analysis.web.loader import load_trees

NEVER = 10_000
CREATED = "2026-12-14T00:00:00+00:00"
SETTINGS = RunSettings(mode="batch", threads=1, hash_size=16)
TINY = AnalysisConfig(
    stockfish_version="test",
    analysis_depth_ply=2,
    stockfish_depth_per_ply=[5, 5],
    num_top_moves_per_ply=[2, 2],
    root_threshold=NEVER,
    prune_threshold=NEVER,
)


def root_only() -> PositionNode:
    return PositionNode("root", [], PositionAnalysis(cpl=0, mate=None, pv=None))


def write_result(
    path: Path,
    white: int,
    black: int,
    tree: PositionNode | None = None,
) -> None:
    params = AnalysisParams(white, black, threads=1, hash=16, cfg_id="XS")
    data = AnalysisData(params, "test", tree or root_only())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(msgspec.json.encode(data))


def manifest_of(name: str, ids: list[int], chunk_size: int = 2) -> RunManifest:
    return RunManifest(name, "XS", 0, CREATED, ids, chunk_size)


def run_tiny(
    manifest: RunManifest,
    results_dir: Path,
    evaluator: RuleEvaluator,
) -> list[int]:
    return asyncio.run(
        analyse_run(manifest, TINY, evaluator, SETTINGS, results_dir, lambda: CREATED),
    )


# id convention


def test_dfrc_id_is_chess960_to_dfrc_uid_of_params() -> None:
    for white, black in [(0, 1), (1, 0), (100, 200), (200, 100), (959, 0), (41, 0)]:
        params = AnalysisParams(white, black, threads=1, hash=16, cfg_id="XS")
        assert dfrc_id_of(params) == chess960_to_dfrc_uid(white, black)
        assert dfrc_to_chess960_uids(dfrc_id_of(params)) == (white, black)


def test_standard_position_is_the_diagonal_id_518() -> None:
    params = AnalysisParams(518, 518, threads=1, hash=16, cfg_id="XS")
    assert dfrc_id_of(params) == 518
    assert STANDARD_ID == 518


def test_migration_names_files_by_params_not_by_old_name(tmp_path: Path) -> None:
    write_result(tmp_path / f"{chess960_to_dfrc_uid(200, 100)}.json", 100, 200)
    write_result(tmp_path / "518.json", 518, 518)
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.json")}

    moves = plan_migration(tmp_path)
    assert {m.target.name for m in moves} == {
        f"{chess960_to_dfrc_uid(100, 200)}.json",
        "518.json",
    }
    assert all(m.target.parent == tmp_path / "legacy-xs" for m in moves)
    assert all(m.source.exists() for m in moves)

    apply_moves(moves, copy=False)
    assert list(tmp_path.glob("*.json")) == []
    moved = {m.target.name: m.target.read_bytes() for m in moves}
    assert sorted(moved.values()) == sorted(before.values())


def test_migration_refuses_to_overwrite(tmp_path: Path) -> None:
    write_result(tmp_path / "1.json", 100, 200)
    target = tmp_path / "legacy-xs" / f"{chess960_to_dfrc_uid(100, 200)}.json"
    write_result(target, 100, 200)
    with pytest.raises(FileExistsError):
        plan_migration(tmp_path)


# sampling and manifests


def test_sample_is_reproducible_distinct_and_excludes() -> None:
    excluded = set(range(100, 1000))
    for strategy in ("diverse", "random"):
        first = sample_ids(50, 3, excluded, strategy=strategy, candidates=500)
        assert first == sample_ids(50, 3, excluded, strategy=strategy, candidates=500)
        assert first != sample_ids(50, 4, excluded, strategy=strategy, candidates=500)
        assert len(set(first)) == 50
        assert all(0 <= i < TOTAL_POSITIONS and i not in excluded for i in first)


def test_sample_includes_standard_first_unless_excluded() -> None:
    ids = sample_ids(10, 1, set(), include_standard=True, candidates=300)
    assert ids[0] == 518
    assert len(set(ids)) == 10
    skipped = sample_ids(10, 1, {518}, include_standard=True, candidates=300)
    assert 518 not in skipped
    assert len(skipped) == 10


def test_mix_sets_the_type_counts() -> None:
    assert parse_mix("25,25,50") == (25, 25, 50)
    assert type_quotas(10, (25, 25, 50)) == (3, 3, 4)
    for bad in ("50,50", "50,50,10", "-10,10,100", "a,b,c"):
        with pytest.raises(ValueError, match="mix"):
            parse_mix(bad)
    for strategy in ("diverse", "random"):
        ids = sample_ids(
            40, 2, set(), strategy=strategy, mix=(25, 25, 50), candidates=300
        )
        assert count_symmetry_types(ids) == {
            "mirrored": 10,
            "flipped": 10,
            "asymmetric": 20,
        }
        only_asymmetric = sample_ids(
            12,
            2,
            set(),
            strategy=strategy,
            mix=(0, 0, 100),
            candidates=300,
        )
        assert count_symmetry_types(only_asymmetric)["asymmetric"] == 12


def test_sibling_sample_returns_whole_free_groups_in_code_order() -> None:
    blocked = {sibling_group_of(1477).members[3], sibling_group_of(518).members[1]}
    for strategy in ("diverse", "random"):
        ids = sample_ids(
            12,
            5,
            blocked,
            include_standard=True,
            strategy=strategy,
            siblings=True,
            candidates=200,
        )
        assert not blocked & set(ids)
        assert len(set(ids)) == len(ids)
        group_ids, position = [], 0
        while position < len(ids):
            group = sibling_group_of(ids[position])
            size = len(group.members)
            assert ids[position : position + size] == list(members_in_code_order(group))
            group_ids.append(group.group_id)
            position += size
        assert len(group_ids) == len(set(group_ids)) == 12
        assert not blocked & {i for g in group_ids for i in sibling_group_of(g).members}

    free = sample_ids(
        12, 5, set(), include_standard=True, siblings=True, candidates=200
    )
    assert free[: len(sibling_group_of(518).members)] == list(
        members_in_code_order(sibling_group_of(518))
    )
    assert len(OPERATION_CODES) == 8


def test_chunks_and_resume_set() -> None:
    assert plan_chunks([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert plan_chunks([], 4) == []
    assert pending_ids([5, 6, 7, 8], {6, 8}) == [5, 7]


def test_manifest_round_trip(tmp_path: Path) -> None:
    manifest = RunManifest(
        "pilot",
        "S2",
        7,
        CREATED,
        list(range(23)),
        4,
        'a "note"',
        "diverse",
        [25, 25, 50],
        True,
    )
    path = manifest_path(tmp_path, "pilot")
    write_manifest(path, manifest)
    assert load_manifest(path) == manifest
    with pytest.raises(FileExistsError):
        write_manifest(path, manifest)


def test_old_manifest_without_new_fields_still_loads(tmp_path: Path) -> None:
    path = manifest_path(tmp_path, "old")
    path.write_text(
        f'name = "old"\nconfig_id = "S2"\nseed = 1\ncreated = "{CREATED}"\nids = [1, 2]\n',
    )
    manifest = load_manifest(path)
    assert (manifest.strategy, manifest.mix, manifest.siblings) == (None, None, False)


def test_create_run_excludes_analysed_and_manifested_ids(tmp_path: Path) -> None:
    analysis_dir, runs_dir = tmp_path / "analysis", tmp_path / "runs"
    write_result(analysis_dir / "old" / "5.json", 5, 5)
    write_result(analysis_dir / "7.json", 1, 0)  # flat legacy file: id from params
    other = manifest_of("other", [10, 11, 12])
    runs_dir.mkdir()
    write_manifest(manifest_path(runs_dir, "other"), other)
    assert manifested_ids(runs_dir) == {10, 11, 12}

    blocked = {5, 10, 11, 12, chess960_to_dfrc_uid(1, 0)}
    created = create_run(
        runs_dir,
        analysis_dir,
        "new",
        "S2",
        200,
        seed=1,
        created=CREATED,
        include_standard=True,
        chunk_size=3,
        candidates=500,
    )
    assert created.strategy == "diverse"
    assert created.mix == [25, 25, 50]
    assert not created.siblings
    assert created.ids[0] == 518
    assert len(set(created.ids)) == 200
    assert not blocked & set(created.ids)
    assert load_manifest(manifest_path(runs_dir, "new")) == created

    with pytest.raises(FileExistsError):
        create_run(runs_dir, analysis_dir, "new", "S2", 5, seed=1, created=CREATED)


def test_status_counts_done_and_total_per_type(tmp_path: Path) -> None:
    ids = [518, 498255, 1477]
    manifest = manifest_of("typed", ids)
    write_result(tmp_path / "typed" / "518.json", 518, 518)
    status = run_status(manifest, tmp_path / "typed")
    assert status.by_type == (
        ("mirrored", 1, 1),
        ("flipped", 0, 1),
        ("asymmetric", 0, 1),
    )
    assert "mirrored 1/1  flipped 0/1  asymmetric 0/1" in format_status(status)


# start


def test_run_writes_resumes_and_never_overwrites(tmp_path: Path) -> None:
    ids = [518, 40279, 12345]
    manifest = manifest_of("tiny", ids)
    results_dir = tmp_path / "tiny"
    evaluator = RuleEvaluator()

    assert run_tiny(manifest, results_dir, evaluator) == ids
    assert sorted(p.name for p in results_dir.iterdir()) == sorted(
        f"{i}.json" for i in ids
    )
    for dfrc_id in ids:
        data = msgspec.json.decode(
            (results_dir / f"{dfrc_id}.json").read_bytes(),
            type=AnalysisData,
        )
        white, black = dfrc_to_chess960_uids(dfrc_id)
        assert (data.params.white_id, data.params.black_id) == (white, black)
        assert dfrc_id_of(data.params) == dfrc_id
        assert data.params.cfg_id == "XS"
        assert (data.params.threads, data.params.hash) == (1, 16)
        assert data.analyzer == "local"
        assert data.meta is not None
        assert data.meta.engine == "rule-evaluator"
        assert data.meta.config == TINY
        assert data.meta.mode == "batch"
        assert data.meta.timestamp == CREATED
        assert data.analysis_tree.children
        board = build_dfrc_board(white, black)
        board.push(board.parse_uci(data.analysis_tree.children[0].move))

    calls = len(evaluator.calls)
    contents = {p.name: p.read_bytes() for p in results_dir.iterdir()}
    assert run_tiny(manifest, results_dir, evaluator) == []
    assert len(evaluator.calls) == calls
    assert {p.name: p.read_bytes() for p in results_dir.iterdir()} == contents


def test_run_resumes_after_partial_results(tmp_path: Path) -> None:
    results_dir = tmp_path / "partial"
    write_result(results_dir / "40279.json", 41, 0)
    sentinel = (results_dir / "40279.json").read_bytes()
    manifest = manifest_of("partial", [518, 40279, 12345])

    assert run_tiny(manifest, results_dir, RuleEvaluator()) == [518, 12345]
    assert (results_dir / "40279.json").read_bytes() == sentinel
    assert not list(results_dir.glob("*.tmp"))


def test_save_position_refuses_existing_file(tmp_path: Path) -> None:
    meta = AnalysisMeta("e", TINY, "batch", CREATED)
    save_position(tmp_path, 518, root_only(), meta, SETTINGS, "XS")
    before = (tmp_path / "518.json").read_bytes()
    with pytest.raises(FileExistsError):
        save_position(tmp_path, 518, root_only(), meta, SETTINGS, "S2")
    assert (tmp_path / "518.json").read_bytes() == before


# loader and web keys


def test_loader_keys_nested_runs_and_flat_files(tmp_path: Path) -> None:
    write_result(tmp_path / "7.json", 1, 0)
    write_result(tmp_path / "pilot" / "518.json", 518, 518)
    write_result(tmp_path / "legacy-xs" / "40279.json", 41, 0)

    trees = load_trees(tmp_path)
    assert set(trees) == {"7", "pilot:518", "legacy-xs:40279"}
    assert all(key == tree.key for key, tree in trees.items())
    assert trees["pilot:518"].white_id == 518


def test_web_api_serves_nested_run_keys(tmp_path: Path) -> None:
    board = build_dfrc_board(518, 518)
    first = next(iter(board.legal_moves))
    after = board.copy()
    after.push(first)
    reply = next(iter(after.legal_moves))
    leaf = PositionNode(reply.uci(), [], PositionAnalysis(cpl=0, mate=None, pv=None))
    child = PositionNode(
        first.uci(),
        [leaf],
        PositionAnalysis(cpl=0, mate=None, pv=None),
    )
    tree = PositionNode("root", [child], PositionAnalysis(cpl=0, mate=None, pv=None))
    write_result(tmp_path / "pilot" / "518.json", 518, 518, tree)

    client = TestClient(create_app(tmp_path))
    positions = client.get("/api/positions").json()
    assert [p["key"] for p in positions] == ["pilot:518"]
    response = client.post(
        "/api/positions/pilot:518/analysis",
        json={"variant": "count_v1", "params": {}},
    )
    assert response.status_code == 200
    assert response.json()["position"]["key"] == "pilot:518"
