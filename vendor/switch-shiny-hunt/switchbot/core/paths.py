"""Where the project's files live: data/raw (immutable inputs) and data/processed (outputs).

Every package imports these, so this module imports nothing from switchbot.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"  # clips are only added, except by prune_warmups and compress_file
PROCESSED_DIR = ROOT / "data" / "processed"
TARGETS = "targets"  # data/raw/targets/<id>/ and data/processed/targets/<id>/


def target_dir(base: str | os.PathLike, tid: str) -> Path:
    """base/targets/<tid>: the folder of one target's files under data/raw or data/processed."""
    return Path(base) / TARGETS / tid
