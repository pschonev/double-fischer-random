import asyncio
import shutil
from pathlib import Path

import msgspec
import polars as pl
import pytest
from legacy_data import LEGACY_DIR
from rule_evaluator import RuleEvaluator

from dfrc_analysis.analysis.config import AnalysisConfig
from dfrc_analysis.analysis.packing import (
    delete_packed_json,
    find_parts,
    pack_run,
    packed_ids,
    read_parts,
    read_run,
)
from dfrc_analysis.analysis.results import (
    AnalysisData,
    AnalysisMeta,
    AnalysisParams,
    PositionAnalysis,
    PositionNode,
)
from dfrc_analysis.positions.positions import build_dfrc_board, dfrc_to_chess960_uids
from dfrc_analysis.runs.cli import pack
from dfrc_analysis.runs.execute import RunSettings, analyse_run
from dfrc_analysis.runs.manifest import RunManifest
from dfrc_analysis.runs.plan import analysed_ids, done_ids
from dfrc_analysis.runs.status import run_status
from dfrc_analysis.web.loader import load_trees

BENCH_DIR = Path("archive/no-castling/analysis/bench-2026-12-14-batch_1")
CREATED = "2026-12-14T00:00:00+00:00"
NEVER = 10_000
SETTINGS = RunSettings(mode="batch", threads=1, hash_size=16)
TINY = AnalysisConfig(
    stockfish_version="test",
    analysis_depth_ply=2,
    stockfish_depth_per_ply=[5, 5],
    num_top_moves_per_ply=[2, 2],
    root_threshold=NEVER,
    prune_threshold=NEVER,
)


def encoded(data: AnalysisData) -> bytes:
    return msgspec.json.encode(data)


def decode_file(path: Path) -> AnalysisData:
    return msgspec.json.decode(path.read_bytes(), type=AnalysisData)


def edge_case_tree() -> PositionNode:
    """None vs empty pv, parent_eval None vs all-None struct, parent pv, terminal."""
    leaf = PositionNode(
        "h7h8",
        [],
        PositionAnalysis(None, None, None),
        None,
        "checkmate",
    )
    first = PositionNode(
        "e2e4",
        [],
        PositionAnalysis(None, None, None),
        PositionAnalysis(None, None, None),
    )
    second = PositionNode(
        "d2d4",
        [leaf],
        PositionAnalysis(5, None, []),
        PositionAnalysis(-3, 2, ["d2d4", "d7d5"]),
    )
    return PositionNode(
        "root",
        [first, second],
        PositionAnalysis(10, None, ["e2e4"]),
    )


def write_data(run_dir: Path, dfrc_id: int, tree: PositionNode | None = None) -> Path:
    white, black = dfrc_to_chess960_uids(dfrc_id)
    params = AnalysisParams(white, black, threads=1, hash=16, cfg_id="XS")
    meta = AnalysisMeta("sf", TINY, "batch", CREATED)
    data = AnalysisData(params, "test", tree or edge_case_tree(), meta)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"{dfrc_id}.json"
    path.write_bytes(msgspec.json.encode(data))
    return path


def legal_tree(dfrc_id: int, cpl: int = 20) -> PositionNode:
    """Root with two legal replies, so the loader replays it."""
    board = build_dfrc_board(*dfrc_to_chess960_uids(dfrc_id))
    children = [
        PositionNode(
            move.uci(),
            [],
            PositionAnalysis(None, None, None),
            PositionAnalysis(cpl + 5 * i, None, None),
        )
        for i, move in enumerate(list(board.legal_moves)[:2])
    ]
    return PositionNode("root", children, PositionAnalysis(cpl, None, ["e2e4"]))


def test_round_trip_of_archived_real_files(tmp_path: Path) -> None:
    for source in (BENCH_DIR, LEGACY_DIR):
        shutil.copytree(source, tmp_path / "analysis" / source.name)
    out = tmp_path / "results"

    for run_dir in sorted((tmp_path / "analysis").iterdir()):
        result = pack_run(run_dir, out)
        sources = {int(p.stem): decode_file(p) for p in run_dir.glob("*.json")}
        assert result.part is not None
        assert set(result.dfrc_ids) == set(sources)
        packed = read_run(out, run_dir.name)
        assert packed.keys() == sources.keys()
        assert all(encoded(packed[i]) == encoded(data) for i, data in sources.items())

    bench = read_run(out, BENCH_DIR.name)
    legacy = read_run(out, LEGACY_DIR.name)
    assert all(data.meta is not None for data in bench.values())
    assert any(data.meta is None for data in legacy.values())
    assert any(
        child.parent_eval is not None
        for data in bench.values()
        for child in data.analysis_tree.children
    )
    assert {(r.run, r.dfrc_id) for r in read_parts(out)} == {
        (BENCH_DIR.name, i) for i in bench
    } | {(LEGACY_DIR.name, i) for i in legacy}


def test_none_and_empty_cases_survive(tmp_path: Path) -> None:
    run_dir, out = tmp_path / "analysis" / "edge", tmp_path / "results"
    write_data(run_dir, 518)
    pack_run(run_dir, out)

    root = read_run(out, "edge")[518].analysis_tree
    first, second = root.children
    assert first.analysis == PositionAnalysis(None, None, None)
    assert first.parent_eval == PositionAnalysis(None, None, None)
    assert second.analysis.pv == []
    assert second.parent_eval == PositionAnalysis(-3, 2, ["d2d4", "d7d5"])
    leaf = second.children[0]
    assert (leaf.analysis.pv, leaf.parent_eval, leaf.terminal) == (
        None,
        None,
        "checkmate",
    )
    assert root.parent_eval is None


def test_parquet_schemas_and_row_order(tmp_path: Path) -> None:
    run_dir, out = tmp_path / "analysis" / "edge", tmp_path / "results"
    write_data(run_dir, 518)
    write_data(run_dir, 40279)
    part = pack_run(run_dir, out).part
    assert part is not None

    nodes = pl.read_parquet(part.nodes)
    assert dict(nodes.schema) == {
        "dfrc_id": pl.Int32,
        "node": pl.Int32,
        "parent": pl.Int32,
        "move": pl.String,
        "cp": pl.Int32,
        "mate": pl.Int32,
        "has_parent_eval": pl.Boolean,
        "parent_cp": pl.Int32,
        "parent_mate": pl.Int32,
        "terminal": pl.String,
    }
    assert nodes["dfrc_id"].to_list() == [518] * 4 + [40279] * 4
    assert nodes["node"].to_list() == [0, 1, 2, 3] * 2
    assert nodes["parent"].to_list()[:4] == [None, 0, 0, 2]
    pvs = pl.read_parquet(part.pv)
    assert dict(pvs.schema)["pv"] == pl.List(pl.String)
    assert pvs.filter(pl.col("dfrc_id") == 518)["which"].to_list() == [
        "own",
        "own",
        "parent",
    ]


def test_second_pack_writes_nothing_then_new_ids_go_to_part_two(
    tmp_path: Path,
) -> None:
    run_dir, out = tmp_path / "analysis" / "r", tmp_path / "results"
    write_data(run_dir, 518)
    first = pack_run(run_dir, out)
    assert first.part is not None
    assert first.part.number == 1
    assert first.part.nodes.name == "r.part-01.nodes.parquet"
    before = {p.name: p.read_bytes() for p in out.iterdir()}

    again = pack_run(run_dir, out)
    assert again.part is None
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before

    write_data(run_dir, 40279)
    second = pack_run(run_dir, out)
    assert second.part is not None
    assert second.part.number == 2
    assert second.dfrc_ids == (40279,)
    assert packed_ids(out, "r") == {518, 40279}
    assert list(pl.read_parquet(second.part.positions)["dfrc_id"]) == [40279]
    assert {p.name: p.read_bytes() for p in out.iterdir() if p.name in before} == before
    assert [(p.run, p.number) for p in find_parts(out)] == [("r", 1), ("r", 2)]
    assert not list(out.glob("*.tmp"))


def test_existing_part_file_is_never_overwritten(tmp_path: Path) -> None:
    run_dir, out = tmp_path / "analysis" / "r", tmp_path / "results"
    write_data(run_dir, 518)
    out.mkdir()
    orphan = out / "r.part-01.nodes.parquet"
    orphan.write_bytes(b"keep me")

    with pytest.raises(FileExistsError):
        pack_run(run_dir, out)
    assert orphan.read_bytes() == b"keep me"
    assert sorted(p.name for p in out.iterdir()) == ["r.part-01.nodes.parquet"]


def test_delete_json_removes_only_packed_files(tmp_path: Path) -> None:
    run_dir, out = tmp_path / "analysis" / "r", tmp_path / "results"
    old = write_data(run_dir, 518)
    pack_run(run_dir, out)
    new = write_data(run_dir, 40279)

    deleted = delete_packed_json(run_dir, out)
    assert deleted == [old]
    assert not old.exists()
    assert new.exists()
    assert read_run(out, "r").keys() == {518}


def test_delete_json_refuses_when_json_differs_from_packed_copy(
    tmp_path: Path,
) -> None:
    run_dir, out = tmp_path / "analysis" / "r", tmp_path / "results"
    first = write_data(run_dir, 518)
    second = write_data(run_dir, 40279)
    pack_run(run_dir, out)
    changed = edge_case_tree()
    changed.analysis = PositionAnalysis(11, None, ["e2e4"])
    write_data(run_dir, 40279, changed)

    with pytest.raises(ValueError, match="40279"):
        delete_packed_json(run_dir, out)
    assert first.exists()
    assert second.exists()


def test_cli_pack_all_with_delete_json(tmp_path: Path) -> None:
    analysis, out = tmp_path / "analysis", tmp_path / "results"
    write_data(analysis / "a", 518)
    write_data(analysis / "b", 40279)

    pack(analysis_dir=analysis, results_dir=out, all_runs=True, delete_json=True)
    assert sorted(p.name for p in out.glob("*.positions.parquet")) == [
        "a.part-01.positions.parquet",
        "b.part-01.positions.parquet",
    ]
    assert not list(analysis.glob("*/*.json"))

    with pytest.raises(ValueError, match="exactly one"):
        pack(analysis_dir=analysis, results_dir=out)


def test_packed_ids_count_as_done_and_analysed(tmp_path: Path) -> None:
    analysis, out = tmp_path / "analysis", tmp_path / "results"
    write_data(analysis / "r", 518)
    write_data(analysis / "other", 40279)
    pack_run(analysis / "r", out)
    delete_packed_json(analysis / "r", out)
    write_data(analysis / "r", 12345)

    assert done_ids(analysis / "r") == {12345}
    assert done_ids(analysis / "r", out) == {518, 12345}
    assert analysed_ids(analysis) == {12345, 40279}
    assert analysed_ids(analysis, out) == {518, 12345, 40279}


def test_run_skips_packed_positions(tmp_path: Path) -> None:
    run_dir, out = tmp_path / "analysis" / "tiny", tmp_path / "results"
    manifest = RunManifest("tiny", "XS", 0, CREATED, [518, 40279, 12345], 2)
    evaluator = RuleEvaluator()

    def run() -> list[int]:
        return asyncio.run(
            analyse_run(
                manifest,
                TINY,
                evaluator,
                SETTINGS,
                run_dir,
                lambda: CREATED,
                packed_dir=out,
            ),
        )

    assert run() == [518, 40279, 12345]
    pack_run(run_dir, out)
    delete_packed_json(run_dir, out)
    assert not list(run_dir.glob("*.json"))

    calls = len(evaluator.calls)
    assert run() == []
    assert len(evaluator.calls) == calls
    assert not list(run_dir.glob("*.json"))
    packed = read_run(out, "tiny")
    assert packed.keys() == {518, 40279, 12345}
    assert all(data.analysis_tree.children for data in packed.values())


def test_status_works_on_a_packed_only_run(tmp_path: Path) -> None:
    run_dir, out = tmp_path / "analysis" / "typed", tmp_path / "results"
    write_data(run_dir, 518, legal_tree(518))
    pack_run(run_dir, out)
    delete_packed_json(run_dir, out)
    manifest = RunManifest("typed", "XS", 0, CREATED, [518, 498255], 2)

    status = run_status(manifest, run_dir, out)
    assert (status.total, status.done, status.balanced) == (2, 1, 1)
    assert status.by_type == (
        ("mirrored", 1, 1),
        ("flipped", 0, 1),
        ("asymmetric", 0, 0),
    )


def test_load_trees_sees_packed_and_unpacked_and_prefers_packed(
    tmp_path: Path,
) -> None:
    analysis, out = tmp_path / "analysis", tmp_path / "results"
    write_data(analysis / "a", 534, legal_tree(534))
    write_data(analysis / "b", 518, legal_tree(518, cpl=20))
    pack_run(analysis / "b", out)
    write_data(analysis / "b", 518, legal_tree(518, cpl=99))

    assert set(load_trees(analysis)) == {"a:534", "b:518"}
    trees = load_trees(analysis, out)
    assert set(trees) == {"a:534", "b:518"}
    assert trees["b:518"].root.eval_cp == 20
    assert trees["a:534"].root.eval_cp == 20
    assert all(key == tree.key for key, tree in trees.items())
