#!/usr/bin/env python3
"""Compatibility shim forwarding to repository root `packer/m5_artifact.py`."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import runpy
import sys

_REAL = Path(__file__).resolve().parents[2] / "packer" / "m5_artifact.py"
if not _REAL.is_file():
    raise FileNotFoundError(f"Canonical packer entrypoint not found: {_REAL}")

if __name__ == "__main__":
    if str(_REAL.parent) not in sys.path:
        sys.path.insert(0, str(_REAL.parent))
    runpy.run_path(str(_REAL), run_name="__main__")
else:
    if str(_REAL.parent) not in sys.path:
        sys.path.insert(0, str(_REAL.parent))
    _spec = importlib.util.spec_from_file_location(__name__, _REAL)
    if _spec is None or _spec.loader is None:
        raise ImportError(f"Unable to load canonical packer module from {_REAL}")
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[__name__] = _mod
    _spec.loader.exec_module(_mod)
    globals().update(_mod.__dict__)
