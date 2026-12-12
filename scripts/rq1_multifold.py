"""Multi-fold walk-forward extension of RQ1 (the follow-up promised in deviation D6).

Tiles non-overlapping 6-day folds (4 train : 2 held-out test days, the exact
registered fold shape) backward from 2026-06-12 across the clean archive
window, so the registered fold (20260601-20260606) is one of them:

    20260502-07, 20260508-13, 20260514-19, 20260520-25,
    20260526-31, 20260601-06 (registered), 20260607-12

Each fold is executed by the current historical-mode pipeline (scripts/rq1_hl.py
as a subprocess): z-stats frozen on the fold's first train day, 4:2 split,
paired DeLong on the held-out days. Raw days are recomputed under that fold's
frozen statistics; historical day caches are never reused or overwritten.
Every requested day must be present and usable.

Aggregation reports, per symbol: per-fold delta-AUC and DeLong p, the
across-fold mean with a one-sample t over folds, and a sign count -- the
"panel null" upgrade of the single-fold Table 2, plus a LaTeX-ready table.

Usage (set AEGIS_ROOT to the raw archive directory first):
    python scripts/rq1_multifold.py --coins BTC --run          # one coin, all folds
    python scripts/rq1_multifold.py --aggregate-only           # after all coins done
    python scripts/rq1_multifold.py --dry-run                  # print the fold plan
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "rq1_multifold"

FOLDS = [
    ("20260502", "20260507"),
    ("20260508", "20260513"),
    ("20260514", "20260519"),
    ("20260520", "20260525"),
    ("20260526", "20260531"),
    ("20260601", "20260606"),  # the registered fold
    ("20260607", "20260612"),
]
COINS = ["BTC", "ETH", "SOL", "ORDI", "TIA"]


def run_folds(
    coins: list[str], only_folds: set[str] | None = None, *, out_dir: Path = OUT
) -> bool:
    succeeded = True
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for coin in coins:
        for start, end in FOLDS:
            if only_folds and start not in only_folds:
                continue
            dst = out_dir / f"{coin}_{start}.csv"
            if dst.exists():
                raise FileExistsError(
                    f"Existing fold result cannot be assumed current: {dst}. "
                    "Choose a fresh --output-dir for a new run."
                )
            pending = dst.with_suffix(".pending.csv")
            pending.unlink(missing_ok=True)
            log = out_dir / f"{coin}_{start}.log"
            print(f"[mf] {coin} {start}-{end}: running ...", flush=True)
            with log.open("w", encoding="utf-8") as lf:
                rc = subprocess.call(
                    [
                        sys.executable,
                        "-u",
                        str(REPO / "scripts" / "rq1_hl.py"),
                        "--coin",
                        coin,
                        "--start",
                        start,
                        "--end",
                        end,
                        "--output",
                        str(pending),
                    ],
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    cwd=str(REPO),
                    env={**os.environ},
                )
            if rc == 0 and pending.exists():
                pending.replace(dst)
                print(f"[mf] {coin} {start}-{end}: done", flush=True)
            else:
                succeeded = False
                pending.unlink(missing_ok=True)
                print(
                    f"[mf] {coin} {start}-{end}: FAILED rc={rc} (see {log.name})",
                    flush=True,
                )

    return succeeded


def aggregate(out_dir: Path = OUT) -> None:
    import numpy as np
    from scipy import stats

    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== RQ1 multi-fold aggregation ===", flush=True)
    latex_rows = []
    for coin in COINS:
        rows = []
        for start, _ in FOLDS:
            p = out_dir / f"{coin}_{start}.csv"
            if not p.exists():
                continue
            with p.open() as f:
                r = next(csv.DictReader(f))
            rows.append(
                (
                    start,
                    float(r["delong_delta"]),
                    float(r["delong_p"]),
                    float(r["rev_rate_test"]),
                    int(r["n_test"]),
                )
            )
        if not rows:
            print(f"  {coin}: no folds yet", flush=True)
            continue
        d = np.array([x[1] for x in rows])
        mean = d.mean()
        pt = stats.ttest_1samp(d, 0.0).pvalue if len(d) >= 3 else float("nan")
        npos = int((d > 0).sum())
        print(
            f"  {coin}: K={len(d)} folds  mean dAUC={mean:+.4f}  "
            f"fold-t p={pt:.3g}  positive folds {npos}/{len(d)}",
            flush=True,
        )
        for start, dd, pp, rate, n in rows:
            reg = " (registered)" if start == "20260601" else ""
            print(
                f"    {start}: dAUC={dd:+.4f} p={pp:.3f} rate={rate:.3f} n={n}{reg}",
                flush=True,
            )
        by_start = {x[0]: x[1] for x in rows}
        cells = " & ".join(
            f"${by_start[s] * 1000:+.1f}$" if s in by_start else "--" for s, _ in FOLDS
        )
        latex_rows.append(f"{coin} & {cells} & ${mean * 1000:+.1f}$ & ${pt:.2f}$ \\\\")

    if latex_rows:
        print(
            "\n%% LaTeX (delta-AUC in milli-AUC units, folds in date order):",
            flush=True,
        )
        heads = " & ".join(s[4:6] + "/" + s[6:8] for s, _ in FOLDS)
        print(f"%% Symbol & {heads} & mean & fold-$t$ $p$ \\\\", flush=True)
        for row in latex_rows:
            print(row, flush=True)

    outcsv = out_dir / "summary.csv"
    with outcsv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "coin",
                "fold_start",
                "delong_delta",
                "delong_p",
                "rev_rate_test",
                "n_test",
            ]
        )
        for coin in COINS:
            for start, _ in FOLDS:
                p = out_dir / f"{coin}_{start}.csv"
                if not p.exists():
                    continue
                with p.open() as fh:
                    r = next(csv.DictReader(fh))
                w.writerow(
                    [
                        coin,
                        start,
                        r["delong_delta"],
                        r["delong_p"],
                        r["rev_rate_test"],
                        r["n_test"],
                    ]
                )
    print(f"\nwrote {outcsv}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", default=",".join(COINS))
    ap.add_argument(
        "--folds",
        default="",
        help="comma list of fold start tags to run (default: all)",
    )
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=OUT)
    args = ap.parse_args()

    if args.dry_run:
        print("fold plan (start, end; 4 train + 2 test days each):")
        for s, e in FOLDS:
            print(f"  {s} - {e}" + ("  <- registered fold" if s == "20260601" else ""))
        print(f"coins: {args.coins}")
        print(f"AEGIS_ROOT = {os.environ.get('AEGIS_ROOT', '(default)')}")
        return 0
    if args.aggregate_only:
        aggregate(args.output_dir)
        return 0
    if args.run:
        only = {f.strip() for f in args.folds.split(",") if f.strip()} or None
        succeeded = run_folds(
            [c.strip().upper() for c in args.coins.split(",")],
            only,
            out_dir=args.output_dir,
        )
        if succeeded:
            aggregate(args.output_dir)
        return 0 if succeeded else 1
    print("pass --run, --aggregate-only, or --dry-run")
    return 2


if __name__ == "__main__":
    sys.exit(main())
