#!/usr/bin/env python3
"""Compatibility shim forwarding to repository root `encoder/m5_mivfp4_quantize.py`."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import runpy
import sys

_ROOT = Path(__file__).resolve().parents[2]
_REAL = _ROOT / "encoder" / "m5_mivfp4_quantize.py"
_PACKER_DIR = _ROOT / "packer"
if not _REAL.is_file():
    raise FileNotFoundError(f"Canonical encoder entrypoint not found: {_REAL}")

for _d in (str(_REAL.parent), str(_PACKER_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

if __name__ == "__main__":
    runpy.run_path(str(_REAL), run_name="__main__")
else:
    _spec = importlib.util.spec_from_file_location(__name__, _REAL)
    if _spec is None or _spec.loader is None:
        raise ImportError(f"Unable to load canonical encoder module from {_REAL}")
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[__name__] = _mod
    _spec.loader.exec_module(_mod)
    globals().update(_mod.__dict__)
