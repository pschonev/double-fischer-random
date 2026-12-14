from pathlib import Path

ANALYSIS_DIR = Path("analysis")
MIGRATED_DIR = ANALYSIS_DIR / "legacy-xs"

# The 73 legacy XS files are flat before scripts/migrate_legacy_ids.py and in legacy-xs/ after.
MIGRATED = MIGRATED_DIR.is_dir()
LEGACY_DIR = MIGRATED_DIR if MIGRATED else ANALYSIS_DIR
# params white 41, black 0 (root only, cpl -57): old name 1000, id convention name 40279
LEGACY_FILE_1000 = LEGACY_DIR / ("40279.json" if MIGRATED else "1000.json")
