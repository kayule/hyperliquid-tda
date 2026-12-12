"""HAR-RV volatility competitor for the static-PD lift (exploratory).

GARCH(1,1) is a weak volatility competitor on a 1 s crypto grid; the natural one
is a HAR-style realized-volatility cascade. We build a HAR-RV block (trailing
realized variance at three horizons, 1 min / 5 min / 30 min, computed on the
1 s mid grid, as of each decision), add it to the micro baseline, and re-run the
static incremental test against it. If static still lifts over base+HAR-RV,
the "not reducible to conditional volatility" claim holds against a much
stronger volatility baseline than GARCH.

Reports, per coin:
    base            -> +static      (registered secondary, reference)
    base + HAR-RV   -> +static      (does static survive a proper RV baseline?)
    base + GARCH    -> +static      (as in paper2_followup2.py, side by side)
    base            -> +HAR-RV      (HAR-RV standalone strength)

    PYTHONPATH=src python3 scripts/paper2_har_baseline.py --coins BTC,ETH,SOL \
        --start 20260427 --end 20260612 --train-end 20260511 --i-am-exploratory
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from paper2_followup2 import _ev, _yyyymmdd_to_us, assemble

US = 1_000_000


def har_rv_block(b, mid, ts_grid, args, windows_s=(60, 300, 1800)):
    """Return the trailing realized variance at each horizon, as of each decision.

    RV_w(t) is the sum of squared 1 s log returns over (t - w, t].
    """
    lm = np.log(np.where(mid > 0, mid, np.nan))
    dl = np.diff(lm, prepend=lm[0])
    r2 = np.nan_to_num(dl) ** 2
    csum = np.concatenate([[0.0], np.cumsum(r2)])
    gi = np.clip(
        np.searchsorted(ts_grid, b.decision_ts, side="right") - 1, 0, len(mid) - 1
    )
    cols = []
    for w in windows_s:
        wk = w // args.grid_sec
        lo = np.clip(gi - wk, 0, None)
        cols.append((csum[gi + 1] - csum[lo]).reshape(-1, 1))
    return np.hstack(cols).astype(np.float64)


def garch_col(b, mid, ts_grid, args):
    try:
        from arch import arch_model
    except Exception as e:
        print(f"   [garch skip] arch not installed: {e}", flush=True)
        return None
    gi = np.clip(
        np.searchsorted(ts_grid, b.decision_ts, side="right") - 1, 0, len(mid) - 1
    )
    lm = np.log(np.where(mid[gi] > 0, mid[gi], np.nan))
    ret = np.nan_to_num(np.diff(lm, prepend=np.nan)) * 1e4
    trm = b.decision_ts < _yyyymmdd_to_us(args.train_end)
    res = arch_model(ret[trm], mean="Zero", vol="Garch", p=1, q=1, rescale=False).fit(
        disp="off", show_warning=False
    )
    cv = (
        arch_model(ret, mean="Zero", vol="Garch", p=1, q=1, rescale=False)
        .fix(res.params)
        .conditional_volatility
    )
    return np.nan_to_num(cv).reshape(-1, 1).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", default="BTC,ETH,SOL")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--train-end", required=True)
    ap.add_argument("--grid-sec", type=int, default=1)
    ap.add_argument("--horizon-sec", type=int, default=30)
    ap.add_argument("--window-steps", type=int, default=60)
    ap.add_argument("--embed-dim", type=int, default=3)
    ap.add_argument("--stride", type=int, default=60)
    ap.add_argument("--train-days", type=int, default=14)
    ap.add_argument("--test-days", type=int, default=5)
    ap.add_argument("--step-days", type=int, default=5)
    ap.add_argument("--i-am-exploratory", action="store_true")
    args = ap.parse_args()
    if not args.i_am_exploratory:
        print("REFUSING: pass --i-am-exploratory.")
        return 2

    for coin in [c.strip() for c in args.coins.split(",")]:
        b, mid, ts_grid, _, _, info = assemble(coin, args)
        base = b.micro
        har = har_rv_block(b, mid, ts_grid, args)
        g = garch_col(b, mid, ts_grid, args)
        print(f"\n== {coin} HAR-RV volatility competitor ==", flush=True)
        r_ref = _ev(b, info, base, b.static_pd, args)
        r_har_std = _ev(b, info, base, har, args)
        r_har = _ev(b, info, np.hstack([base, har]), b.static_pd, args)
        print(
            "   base -> +static:              "
            f"lift={r_ref.mean_lift:+.4f} p={r_ref.p_two_sided:.4g}",
            flush=True,
        )
        print(
            "   base -> +HAR-RV(std):         "
            f"lift={r_har_std.mean_lift:+.4f} p={r_har_std.p_two_sided:.4g}",
            flush=True,
        )
        print(
            "   (base+HAR-RV) -> +static:     "
            f"lift={r_har.mean_lift:+.4f} p={r_har.p_two_sided:.4g}  "
            f"[retained {100 * r_har.mean_lift / max(r_ref.mean_lift, 1e-9):.0f}%]",
            flush=True,
        )
        if g is not None:
            r_gh = _ev(b, info, np.hstack([base, g, har]), b.static_pd, args)
            print(
                "   (base+GARCH+HAR-RV) -> +static: "
                f"lift={r_gh.mean_lift:+.4f} p={r_gh.p_two_sided:.4g}  "
                f"[retained {100 * r_gh.mean_lift / max(r_ref.mean_lift, 1e-9):.0f}%]",
                flush=True,
            )
    print("\n=== HAR BASELINE DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
