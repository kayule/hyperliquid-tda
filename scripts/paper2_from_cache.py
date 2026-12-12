"""Evaluate the static Paper 2 contrast from a schema-1 cache without raw data.

    python scripts/paper2_from_cache.py path/to/BTC.npz

Source hashes are checked against this checkout. Dependency versions are shown
for comparison, not silently equated. No dynamic/zigzag result is produced.
Legacy float32 matrices without provenance are deliberately unsupported.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tda_reversals.paper2.cache import (
    evaluate_cache,
    file_sha256,
    read_cache,
    verify_sources,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    args = ap.parse_args()
    cache = read_cache(args.cache)
    verify_sources(cache, REPO)
    print("Static contrast only; not a reproduction of the dynamic/zigzag result.")
    print(f"cache_sha256={file_sha256(args.cache)}")
    print(f"provenance_kind={cache.metadata['provenance_kind']}")
    print(
        "evaluation_context="
        + json.dumps(
            {
                key: cache.metadata[key]
                for key in (
                    "coin",
                    "requested_dates",
                    "calibration",
                    "evaluation_span_us",
                    "config_sha256",
                    "row_alignment",
                )
            },
            sort_keys=True,
        )
    )
    print(
        "producer_environment="
        + json.dumps(cache.metadata["environment"], sort_keys=True)
    )
    print(
        "current_environment="
        + json.dumps(
            {name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
            sort_keys=True,
        )
    )
    result = evaluate_cache(cache)
    print(result.summary())
    for fold in result.folds:
        print(json.dumps(asdict(fold), sort_keys=True))
    if not result.folds:
        print("No eligible folds; no empirical result was reproduced.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
