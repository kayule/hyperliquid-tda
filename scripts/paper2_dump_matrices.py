"""Build lossless, provenance-bearing Paper 2 static-contrast caches.

Inspection is the default and reads only filenames and sizes. Generation needs
--generate and loads one coin's selected span into memory; it is NOT streaming.
Conservative input, memory and disk guards run before that load. They do not
constitute a guarantee of peak memory usage. Use a sufficiently provisioned host
for the full archive; this script never silently reduces the requested dates.

    python scripts/paper2_dump_matrices.py --coins BTC --start 20260427 \
        --end 20260612 --train-end 20260511 --raw-root /path/to/aegis

Add --generate and explicit resource budgets only after inspecting the span.
Schema 1 stores only micro/static features, labels and decision times. It keeps
assembled float64 precision; raw books and OFI retain the registered runner's
float32 setting. No sequence windows or zigzag are saved. Static-only row
alignment is not asserted equivalent to the historical three-arm run.
"""

from __future__ import annotations

import argparse
import ctypes
import gzip
import os
import platform
import shutil
import sys
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tda_reversals.data.aegis_loader import AegisLoader, missing_archive_files
from tda_reversals.paper2.cache import (
    check_calibration_boundary,
    file_sha256,
    model_config,
    source_sha256,
    write_cache,
)
from tda_reversals.paper2.delay_embedding import WindowPDConfig, select_lag_ami
from tda_reversals.paper2.features import assemble_features
from tda_reversals.paper2.micro_features import MicroConfig
from tda_reversals.paper2.ofi import compute_multilevel_ofi, ofi_on_grid
from tda_reversals.paper2.tail_label import (
    TailLabelConfig,
    build_uniform_mid_grid,
    forward_log_return,
    tail_threshold,
)

US = 1_000_000
MIB = 1024**2
GIB = 1024**3


def _date(value):
    return datetime.strptime(value, "%Y%m%d").replace(tzinfo=UTC)


def _available_memory():
    if sys.platform == "win32":

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                *[
                    (name, ctypes.c_ulonglong)
                    for name in (
                        "total",
                        "available",
                        "page_total",
                        "page_available",
                        "virtual_total",
                        "virtual_available",
                        "extended",
                    )
                ],
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.available)
    elif Path("/proc/meminfo").is_file():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("Cannot determine available RAM; generation refused")


def _preflight(files, args, out_dir):
    compressed = sum(p.stat().st_size for p in files)
    if compressed > args.max_input_mib * MIB:
        raise ValueError(
            "Compressed input exceeds --max-input-mib; no raw load started"
        )
    existing_parent = out_dir.resolve()
    while not existing_parent.exists():
        existing_parent = existing_parent.parent
    if shutil.disk_usage(existing_parent).free < GIB:
        raise ValueError("Generation requires at least 1 GiB free disk")
    # Count expanded bytes with a bounded buffer; refuse before collecting records.
    expanded = 0
    for path in files:
        with gzip.open(path, "rb") as stream:
            while chunk := stream.read(MIB):
                expanded += len(chunk)
                if expanded > args.max_expanded_mib * MIB:
                    raise ValueError("Expanded input exceeds --max-expanded-mib")
    estimate = 8 * expanded + GIB
    if _available_memory() < estimate:
        raise ValueError("Available RAM is below 8x expanded input plus 1 GiB")
    print(f"Preflight: expanded_bytes={expanded}; RAM estimate={estimate}")


def dump(coin, args, out_dir, files):
    out = out_dir / f"{coin}.npz"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite cache: {out}")
    _preflight(files, args, out_dir)
    sources = [
        *sorted((REPO / "src" / "tda_reversals").rglob("*.py")),
        REPO / "scripts/paper2_dump_matrices.py",
        REPO / "scripts/paper2_from_cache.py",
        REPO / "scripts/paper2_eval.py",
        REPO / "pyproject.toml",
    ]
    source_hashes = {p.relative_to(REPO).as_posix(): source_sha256(p) for p in sources}
    raw_hashes = {p.name: file_sha256(p) for p in files}
    loader = AegisLoader(root=args.raw_root)
    book = loader.load_book_snapshots(files, coin, dtype=np.float32)
    trades = loader.load_trades(files, coin)
    if len(book) < 2:
        raise ValueError(f"No usable book span for {coin}")
    step, horizon = args.grid_sec * US, args.horizon_sec * US
    ts_grid, mid = build_uniform_mid_grid(book, book.ts[0], book.ts[-1], step)
    ofi_series = compute_multilevel_ofi(book, dtype=np.float32)
    ofi_best, _ = ofi_on_grid(ofi_series, ts_grid)
    del ofi_series
    train_end_us = int(_date(args.train_end).timestamp() * US)
    train_mask = ts_grid < train_end_us
    if train_mask.sum() <= 20 or train_mask.all():
        raise ValueError("Need more than 20 calibration grid points and a later span")
    lag = int(select_lag_ami(np.nan_to_num(ofi_best[train_mask]), max_lag=20))
    label = TailLabelConfig(
        grid_step_us=step,
        horizon_us=horizon,
        quantile=0.99,
        embargo_us=horizon,
        pred_window_us=horizon,
    )
    returns = forward_log_return(mid, horizon // step)
    theta = float(tail_threshold(returns, train_mask, label.quantile))
    window = WindowPDConfig(
        embed_dim=args.embed_dim,
        embed_lag=lag,
        window_steps=args.window_steps,
        stride=args.stride,
        homology_dims=(0, 1),
    )
    micro = MicroConfig(window_us=horizon)
    bundle = assemble_features(
        book,
        trades,
        label_cfg=label,
        micro_cfg=micro,
        win_cfg=window,
        zz_cfg=None,
        theta=theta,
        with_zigzag=False,
        ofi_dtype=np.float32,
    )
    if bundle.decision_ts.size < 2:
        raise ValueError("Selected span produced fewer than two valid decision rows")
    check_calibration_boundary(
        int(ts_grid[0]),
        train_end_us,
        step,
        horizon,
        int(bundle.decision_ts[0]) + args.train_days * 86_400 * US,
    )
    metadata = {
        "contrast": "micro_vs_micro_plus_static_pd",
        "row_alignment": "static_only_inner_join",
        "provenance_kind": "raw_archive",
        "coin": coin,
        "created_utc": datetime.now(UTC).isoformat(),
        "sources": source_hashes,
        "raw_files": raw_hashes,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **{
                name: version(name)
                for name in (
                    "numpy",
                    "scipy",
                    "polars",
                    "scikit-learn",
                    "ripser",
                )
            },
        },
        "requested_dates": {
            "start_inclusive": args.start,
            "end_inclusive": args.end,
            "train_end_exclusive": args.train_end,
        },
        "observed_book_span_us": [int(book.ts[0]), int(book.ts[-1])],
        "evaluation_span_us": [
            int(bundle.decision_ts[0]),
            int(bundle.decision_ts[-1]) + step,
        ],
        "calibration": {
            "lag": lag,
            "theta": theta,
            "ami_max_lag": 20,
            "grid_start_us": int(ts_grid[0]),
            "grid_end_exclusive_us": int(ts_grid[-1]) + step,
            "train_end_exclusive_us": train_end_us,
            "selected_grid_count": int(train_mask.sum()),
            "last_selected_grid_us": int(ts_grid[train_mask][-1]),
            "finite_return_count": int(np.isfinite(returns[train_mask]).sum()),
            "return_dependency_end_us": int(ts_grid[train_mask][-1]) + horizon,
            "selection": "grid timestamp < train_end; forward H return",
            "note": "Matches runner mask; returns may read H beyond train_end.",
        },
        "config": {
            "label": asdict(label),
            "micro": asdict(micro),
            "window": asdict(window),
            "model": model_config(),
            "book_dtype": "float32",
            "ofi_dtype": "float32",
            "splitter": {
                "train_days": args.train_days,
                "val_days": 0,
                "test_days": args.test_days,
                "step_days": args.step_days,
            },
            "evaluation": {
                "run_shuffle": True,
                "shuffle_seed": 0,
                "min_test_pos": 5,
                "min_train": 200,
            },
        },
        "feature_names": {
            "micro": bundle.micro_names,
            "static": bundle.static_pd_names,
        },
    }
    # Never bind matrices to a hash of files that changed during generation.
    if raw_hashes != {p.name: file_sha256(p) for p in files}:
        raise RuntimeError("Raw input changed during generation; cache not written")
    if source_hashes != {
        p.relative_to(REPO).as_posix(): source_sha256(p) for p in sources
    }:
        raise RuntimeError("Source changed during generation; cache not written")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_cache(
        out,
        {
            "micro": bundle.micro,
            "static": bundle.static_pd,
            "y": bundle.y,
            "decision_ts": bundle.decision_ts,
        },
        metadata,
    )
    print(f"Saved static-only cache: {out}; sha256={file_sha256(out)}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coins", default="BTC,ETH,SOL")
    for flag in ("start", "end", "train-end"):
        ap.add_argument(f"--{flag}", required=True)
    for flag, default in (
        ("grid-sec", 1),
        ("horizon-sec", 30),
        ("window-steps", 60),
        ("embed-dim", 3),
        ("stride", 60),
        ("train-days", 14),
        ("test-days", 5),
        ("step-days", 5),
        ("max-input-mib", 128),
        ("max-expanded-mib", 512),
    ):
        ap.add_argument(f"--{flag}", type=int, default=default)
    ap.add_argument(
        "--raw-root",
        type=Path,
        default=Path(os.environ.get("AEGIS_ROOT", REPO / "data/aegis")),
    )
    ap.add_argument("--out-dir", type=Path, default=REPO / "data/paper2_cache")
    ap.add_argument("--generate", action="store_true", help="Explicitly load raw data")
    args = ap.parse_args()
    try:
        start, end, train_end = (
            _date(v) for v in (args.start, args.end, args.train_end)
        )
    except ValueError as exc:
        ap.error(str(exc))
    if not start < train_end <= end:
        ap.error("Require start < train-end <= end (end is inclusive)")
    if any(type(v) is int and v <= 0 for v in vars(args).values()):
        ap.error("Numeric options must be positive")
    if args.horizon_sec % args.grid_sec:
        ap.error("horizon-sec must be a whole multiple of grid-sec")
    coins = [c.strip().upper() for c in args.coins.split(",")]
    if any(not c.isascii() or not c.isalnum() for c in coins) or len(set(coins)) != len(
        coins
    ):
        ap.error("Coins must be distinct ASCII alphanumeric symbols")
    files = AegisLoader(args.raw_root).day_files(args.start, args.end)
    expected = {
        (start + timedelta(days=i)).strftime("%Y%m%d")
        for i in range((end - start).days + 1)
    }
    missing = missing_archive_files(files, sorted(expected))
    print(
        f"Selected {len(files)} files; "
        f"compressed bytes={sum(p.stat().st_size for p in files)}"
    )
    print(f"Missing day files: {','.join(missing) or 'none'}")
    if not args.generate:
        print(
            "Inspection only: no raw load and no cache written. "
            "Use --generate explicitly."
        )
        return 0
    if missing:
        ap.error("Requested day coverage is incomplete; generation refused")
    for coin in coins:
        dump(coin, args, args.out_dir, files)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
