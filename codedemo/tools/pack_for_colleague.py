"""Pack the project into a single zip for the colleague.

Excludes: __pycache__, *.pyc, .DS_Store, hidden tmp files, the zip itself.
Includes everything else (web, server, tools, models, assets, docs).
"""
from __future__ import annotations
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(r"d:\computex-rectangle")
OUT_DIR = Path(r"d:\Desktop")
STAMP = datetime.now().strftime("%Y%m%d_%H%M")
OUT = OUT_DIR / f"computex-rectangle_{STAMP}.zip"

SKIP_DIRS = {"__pycache__", ".git", ".venv", "venv", "node_modules", ".pytest_cache"}
SKIP_EXTS = {".pyc", ".pyo", ".DS_Store"}
SKIP_NAMES = {".DS_Store", "Thumbs.db"}

def should_skip(path: Path) -> bool:
    parts = set(path.parts)
    if parts & SKIP_DIRS:
        return True
    if path.suffix in SKIP_EXTS or path.name in SKIP_NAMES:
        return True
    # Office 開檔時的 lock file (e.g. ~$DEMO.pptx)
    if path.name.startswith("~$"):
        return True
    return False

count = 0
total_bytes = 0
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for full in ROOT.rglob("*"):
        if not full.is_file():
            continue
        rel = full.relative_to(ROOT)
        if should_skip(rel):
            continue
        size = full.stat().st_size
        zf.write(full, arcname=str(rel))
        count += 1
        total_bytes += size
        if count % 200 == 0:
            sys.stdout.write(f"  packed {count} files ({total_bytes/1024/1024:.1f} MB raw)\n")
            sys.stdout.flush()

print()
print(f"Output: {OUT}")
print(f"  files packed: {count}")
print(f"  raw bytes: {total_bytes/1024/1024:.1f} MB")
print(f"  zip size:  {OUT.stat().st_size/1024/1024:.1f} MB")
