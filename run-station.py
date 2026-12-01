#!/usr/bin/env python3
"""Entry script for Inkling Station (also the PyInstaller and Linux AppImage entry point)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from inkling_station.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
