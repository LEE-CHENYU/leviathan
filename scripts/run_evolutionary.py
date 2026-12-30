#!/usr/bin/env python3
"""Top-level CLI launcher for the non-LLM Evolutionary Leviathan."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolutionary.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
