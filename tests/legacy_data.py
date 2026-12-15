from pathlib import Path

# The 73 legacy XS files (no castling rights, archived 2026-12-15). Tests use them only as
# format fixtures: old file layout, loader, API; never as chess results.
LEGACY_DIR = Path("archive/no-castling/analysis/legacy-xs")
# params white 41, black 0 (root only, cpl -57)
LEGACY_FILE_1000 = LEGACY_DIR / "40279.json"
