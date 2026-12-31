#!/usr/bin/env python3
"""Launch the Evolutionary Leviathan Playable Sandbox web application."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Optional, Sequence

# Avoid OpenBLAS multi-thread spinlock cliff on small (<200x200) relationship matrices
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# Ensure repository root is importable when run directly as `python scripts/run_sandbox.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sandbox.app import build_parser, create_app, main as _sandbox_main


def main(argv: Optional[Sequence[str]] = None) -> int:
    return _sandbox_main(argv)


__all__ = ["build_parser", "create_app", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
