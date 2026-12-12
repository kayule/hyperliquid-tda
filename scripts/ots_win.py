"""Thin wrapper around the OpenTimestamps client for Windows.

python-bitcoinlib (a dependency of opentimestamps-client) locates OpenSSL
via ctypes.util.find_library("ssl"), which fails on Windows where the
DLLs are named libssl-3.dll / libcrypto-3.dll and live in CPython's DLLs
directory. The BN_*/EC_* symbols bitcoinlib binds at import time are in
libcrypto. None of them are used for stamp/upgrade/verify, but the import
must succeed, so point find_library at the bundled libcrypto.

Usage:
    python scripts/ots_win.py stamp docs/prereg_anchor.txt
    python scripts/ots_win.py upgrade docs/prereg_anchor.txt.ots
    python scripts/ots_win.py verify docs/prereg_anchor.txt.ots
"""

from __future__ import annotations

import ctypes.util
import sys
from pathlib import Path

_orig_find_library = ctypes.util.find_library


def _patched_find_library(name: str):
    found = _orig_find_library(name)
    if found is None and ("ssl" in name.lower() or name == "libeay32"):
        candidate = Path(sys.base_prefix) / "DLLs" / "libcrypto-3.dll"
        if candidate.exists():
            return str(candidate)
    return found


ctypes.util.find_library = _patched_find_library

from otsclient.ots import main

sys.argv = ["ots", *sys.argv[1:]]
sys.exit(main())
