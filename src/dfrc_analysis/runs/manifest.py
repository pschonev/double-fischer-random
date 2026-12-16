import json
import re
from pathlib import Path

import msgspec

from dfrc_analysis.positions.positions import N_FRC

NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
DEFAULT_CHUNK_SIZE = 4
IDS_PER_LINE = 10


def validate_name(name: str) -> None:
    """Run names are directory names and web key prefixes: no separators, no ':'."""
    if NAME_PATTERN.fullmatch(name) is None:
        raise ValueError(
            f"invalid run name {name!r}: use letters, digits, '.', '_', '-'",
        )


class RunManifest(msgspec.Struct, frozen=True):
    """A fixed, ordered sample of DFRC ids analysed with one config."""

    name: str
    config_id: str
    seed: int
    created: str  # UTC ISO 8601
    ids: list[int]  # DFRC ids in processing order
    chunk_size: int = DEFAULT_CHUNK_SIZE
    note: str | None = None
    strategy: str | None = None  # "diverse" or "random"; None for older manifests
    mix: list[int] | None = None  # percent mirrored, flipped, asymmetric
    siblings: bool = False  # ids are whole sibling groups, group by group

    def __post_init__(self) -> None:
        validate_name(self.name)
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("ids must be distinct")
        if not all(0 <= i < N_FRC * N_FRC for i in self.ids):
            raise ValueError(f"ids must be in [0, {N_FRC * N_FRC - 1}]")


def manifest_path(runs_dir: Path, name: str) -> Path:
    """Manifest file of the run `name`."""
    validate_name(name)
    return runs_dir / f"{name}.toml"


def render_manifest(manifest: RunManifest) -> str:
    """TOML text of a manifest (msgspec decodes TOML but needs an extra package to encode it)."""
    lines = [
        f"name = {json.dumps(manifest.name)}",
        f"config_id = {json.dumps(manifest.config_id)}",
        f"seed = {manifest.seed}",
        f"created = {json.dumps(manifest.created)}",
        f"chunk_size = {manifest.chunk_size}",
    ]
    if manifest.note is not None:
        lines.append(f"note = {json.dumps(manifest.note, ensure_ascii=False)}")
    if manifest.strategy is not None:
        lines.append(f"strategy = {json.dumps(manifest.strategy)}")
    if manifest.mix is not None:
        lines.append(f"mix = [{', '.join(map(str, manifest.mix))}]")
    if manifest.siblings:
        lines.append("siblings = true")
    rows = [
        manifest.ids[i : i + IDS_PER_LINE]
        for i in range(0, len(manifest.ids), IDS_PER_LINE)
    ]
    body = "".join(f"    {', '.join(map(str, row))},\n" for row in rows)
    return "\n".join(lines) + f"\nids = [\n{body}]\n"


def write_manifest(path: Path, manifest: RunManifest) -> None:
    """Write a new manifest file; raise FileExistsError if it exists."""
    with path.open("x", encoding="utf-8") as f:
        f.write(render_manifest(manifest))


def decode_manifest(data: bytes, name: str) -> RunManifest:
    """Decode manifest TOML; its name must be `name` (the file name without suffix)."""
    manifest = msgspec.toml.decode(data, type=RunManifest)
    if manifest.name != name:
        raise ValueError(f"manifest name {manifest.name!r} != file name {name!r}")
    return manifest


def load_manifest(path: Path) -> RunManifest:
    """Read one manifest; its name must match the file name."""
    return decode_manifest(path.read_bytes(), path.stem)


def manifested_ids(runs_dir: Path) -> set[int]:
    """DFRC ids claimed by any manifest in `runs_dir`."""
    return {
        i for path in sorted(runs_dir.glob("*.toml")) for i in load_manifest(path).ids
    }
