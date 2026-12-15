"""Lossless, immutable Parquet packing of analysis results: one part per pack of a run."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import msgspec
import polars as pl

from dfrc_analysis.analysis.results import (
    AnalysisData,
    AnalysisMeta,
    AnalysisParams,
    PositionAnalysis,
    PositionNode,
)

PART_MARKER = ".part-"
POSITIONS_SUFFIX = ".positions.parquet"
TMP_SUFFIX = ".tmp"
ZSTD_LEVEL = 19

PvOwner = Literal["own", "parent"]
NodeRow = tuple[
    int,  # dfrc_id
    int,  # node (pre-order index, root 0)
    int | None,  # parent node
    str,  # move
    int | None,  # cp
    int | None,  # mate
    bool,  # has_parent_eval
    int | None,  # parent_cp
    int | None,  # parent_mate
    str | None,  # terminal
]
PvRow = tuple[int, int, PvOwner, list[str]]
PackedPositionRow = tuple[int, int, int, int, int, str, str, str | None]

NODES_SCHEMA = {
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
PV_SCHEMA = {
    "dfrc_id": pl.Int32,
    "node": pl.Int32,
    "which": pl.String,
    "pv": pl.List(pl.String),
}
POSITIONS_SCHEMA = {
    "dfrc_id": pl.Int32,
    "white_id": pl.Int32,
    "black_id": pl.Int32,
    "threads": pl.Int32,
    "hash": pl.Int32,
    "cfg_id": pl.String,
    "analyzer": pl.String,
    "meta": pl.String,
}


@dataclass(frozen=True)
class Part:
    """The three files of one part of a run."""

    run: str
    number: int
    nodes: Path
    pv: Path
    positions: Path

    def files(self) -> tuple[Path, Path, Path]:
        return self.nodes, self.pv, self.positions


@dataclass(frozen=True)
class PackResult:
    """What one `pack_run` wrote; `part` is None when there was nothing new."""

    run: str
    part: Part | None
    dfrc_ids: tuple[int, ...]


@dataclass(frozen=True)
class PackedResult:
    """One position read back from a part."""

    run: str
    dfrc_id: int
    data: AnalysisData
    file_name: str


def part_files(out_dir: Path, run: str, number: int, suffix: str = "") -> Part:
    """Paths of part `number` of `run`; `suffix` is appended to every file name."""
    stem = f"{run}{PART_MARKER}{number:02d}"
    return Part(
        run,
        number,
        out_dir / f"{stem}.nodes.parquet{suffix}",
        out_dir / f"{stem}.pv.parquet{suffix}",
        out_dir / f"{stem}{POSITIONS_SUFFIX}{suffix}",
    )


def find_parts(out_dir: Path, run: str | None = None) -> list[Part]:
    """Existing parts in `out_dir` (a part exists once its positions file does), optionally of one run."""
    parts = []
    for path in out_dir.glob(f"*{PART_MARKER}*{POSITIONS_SUFFIX}"):
        name = path.name.removesuffix(POSITIONS_SUFFIX)
        part_run, _, number = name.rpartition(PART_MARKER)
        if run is None or part_run == run:
            parts.append(part_files(out_dir, part_run, int(number)))
    return sorted(parts, key=lambda p: (p.run, p.number))


def packed_ids(out_dir: Path, run: str | None = None) -> set[int]:
    """DFRC ids stored in the parts of `run` (all runs when None)."""
    ids: set[int] = set()
    for part in find_parts(out_dir, run):
        ids.update(pl.read_parquet(part.positions, columns=["dfrc_id"])["dfrc_id"])
    return ids


def _flatten(dfrc_id: int, root: PositionNode) -> tuple[list[NodeRow], list[PvRow]]:
    nodes: list[NodeRow] = []
    pvs: list[PvRow] = []
    stack: list[tuple[PositionNode, int | None]] = [(root, None)]
    while stack:
        node, parent = stack.pop()
        index = len(nodes)
        own, up = node.analysis, node.parent_eval
        nodes.append(
            (
                dfrc_id,
                index,
                parent,
                node.move,
                own.cpl,
                own.mate,
                up is not None,
                None if up is None else up.cpl,
                None if up is None else up.mate,
                node.terminal,
            ),
        )
        if own.pv is not None:
            pvs.append((dfrc_id, index, "own", own.pv))
        if up is not None and up.pv is not None:
            pvs.append((dfrc_id, index, "parent", up.pv))
        stack.extend((child, index) for child in reversed(node.children))
    return nodes, pvs


def _frame(rows: list, schema: Mapping[str, pl.DataType | type]) -> pl.DataFrame:
    columns = {name: [row[i] for row in rows] for i, name in enumerate(schema)}
    return pl.DataFrame(columns, schema=dict(schema))


def _write_part(part: Part, originals: Mapping[int, AnalysisData]) -> None:
    node_rows: list[NodeRow] = []
    pv_rows: list[PvRow] = []
    position_rows: list[PackedPositionRow] = []
    for dfrc_id, data in originals.items():
        nodes, pvs = _flatten(dfrc_id, data.analysis_tree)
        node_rows.extend(nodes)
        pv_rows.extend(pvs)
        p = data.params
        meta = None if data.meta is None else msgspec.json.encode(data.meta).decode()
        position_rows.append(
            (
                dfrc_id,
                p.white_id,
                p.black_id,
                p.threads,
                p.hash,
                p.cfg_id,
                data.analyzer,
                meta,
            ),
        )
    tables = (
        (part.nodes, node_rows, NODES_SCHEMA),
        (part.pv, pv_rows, PV_SCHEMA),
        (part.positions, position_rows, POSITIONS_SCHEMA),
    )
    for path, rows, schema in tables:
        _frame(rows, schema).write_parquet(
            path,
            compression="zstd",
            compression_level=ZSTD_LEVEL,
            statistics=True,
        )


def _build_trees(
    nodes: pl.DataFrame,
    pvs: Mapping[tuple[int, int, str], list[str]],
) -> dict[int, PositionNode]:
    by_position: dict[int, list[PositionNode]] = {}
    for row in nodes.sort("dfrc_id", "node").iter_rows(named=True):
        key = (row["dfrc_id"], row["node"])
        own = PositionAnalysis(row["cp"], row["mate"], pvs.get((*key, "own")))
        up = None
        if row["has_parent_eval"]:
            up = PositionAnalysis(
                row["parent_cp"],
                row["parent_mate"],
                pvs.get((*key, "parent")),
            )
        node = PositionNode(row["move"], [], own, up, row["terminal"])
        members = by_position.setdefault(row["dfrc_id"], [])
        if row["parent"] is not None:
            members[row["parent"]].children.append(node)
        members.append(node)
    return {dfrc_id: members[0] for dfrc_id, members in by_position.items()}


def read_part(part: Part) -> dict[int, AnalysisData]:
    """Reconstruct every position of one part, by DFRC id."""
    pvs = {
        (dfrc_id, node, which): pv
        for dfrc_id, node, which, pv in pl.read_parquet(part.pv).iter_rows()
    }
    trees = _build_trees(pl.read_parquet(part.nodes), pvs)
    results = {}
    for row in pl.read_parquet(part.positions).iter_rows(named=True):
        params = AnalysisParams(
            row["white_id"],
            row["black_id"],
            row["threads"],
            row["hash"],
            row["cfg_id"],
        )
        meta = None
        if row["meta"] is not None:
            meta = msgspec.json.decode(row["meta"], type=AnalysisMeta)
        results[row["dfrc_id"]] = AnalysisData(
            params,
            row["analyzer"],
            trees[row["dfrc_id"]],
            meta,
        )
    return results


def read_run(out_dir: Path, run: str) -> dict[int, AnalysisData]:
    """Every packed position of one run."""
    results: dict[int, AnalysisData] = {}
    for part in find_parts(out_dir, run):
        results.update(read_part(part))
    return results


def read_parts(out_dir: Path) -> Iterator[PackedResult]:
    """Every packed position of every run in `out_dir`."""
    for part in find_parts(out_dir):
        for dfrc_id, data in read_part(part).items():
            yield PackedResult(part.run, dfrc_id, data, part.nodes.name)


def _sources(run_dir: Path) -> dict[int, Path]:
    found = {int(p.stem): p for p in run_dir.glob("*.json") if p.stem.isdigit()}
    return dict(sorted(found.items()))


def _decode(path: Path) -> AnalysisData:
    return msgspec.json.decode(path.read_bytes(), type=AnalysisData)


def _mismatches(
    originals: Mapping[int, AnalysisData],
    packed: Mapping[int, AnalysisData],
) -> list[int]:
    """Ids whose canonical JSON encoding differs between source and packed data."""
    return [
        dfrc_id
        for dfrc_id, data in originals.items()
        if msgspec.json.encode(data) != msgspec.json.encode(packed.get(dfrc_id))
    ]


def pack_run(run_dir: Path, out_dir: Path) -> PackResult:
    """Pack the result JSONs of `run_dir` that no part holds yet into the next part, verified by a round trip."""
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    run = run_dir.name
    parts = find_parts(out_dir, run)
    done = packed_ids(out_dir, run)
    sources = {i: p for i, p in _sources(run_dir).items() if i not in done}
    if not sources:
        return PackResult(run, None, ())
    originals = {dfrc_id: _decode(path) for dfrc_id, path in sources.items()}
    number = max((p.number for p in parts), default=0) + 1
    final = part_files(out_dir, run, number)
    for path in final.files():
        if path.exists():
            raise FileExistsError(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = part_files(out_dir, run, number, TMP_SUFFIX)
    try:
        _write_part(tmp, originals)
        mismatched = _mismatches(originals, read_part(tmp))
        if mismatched:
            raise ValueError(
                f"{run}: packed data differs from the JSON for ids {mismatched}",
            )
        for tmp_path, final_path in zip(tmp.files(), final.files(), strict=True):
            tmp_path.rename(final_path)
    finally:
        for path in tmp.files():
            path.unlink(missing_ok=True)
    return PackResult(run, final, tuple(originals))


def delete_packed_json(run_dir: Path, out_dir: Path) -> list[Path]:
    """Delete the JSON files of `run_dir` that are packed; raise, deleting nothing, if any differs from its packed copy."""
    packed = read_run(out_dir, run_dir.name)
    sources = {i: p for i, p in _sources(run_dir).items() if i in packed}
    originals = {dfrc_id: _decode(path) for dfrc_id, path in sources.items()}
    mismatched = _mismatches(originals, packed)
    if mismatched:
        raise ValueError(
            f"{run_dir.name}: JSON differs from packed copy for ids {mismatched}; "
            "nothing deleted",
        )
    for path in sources.values():
        path.unlink()
    return list(sources.values())
