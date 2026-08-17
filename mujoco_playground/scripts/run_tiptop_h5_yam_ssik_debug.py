#!/usr/bin/env python3
"""Compatibility shim for the old experimental ssik runner name.

Use ``run_tiptop_h5_yam_ssik.py`` for new commands.
"""

from __future__ import annotations

from pathlib import Path
import sys


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_tiptop_h5_yam_ssik import main  # noqa: E402


if __name__ == "__main__":
    main()
