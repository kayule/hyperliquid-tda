"""Loader for the aegis Hyperliquid L2 recorder archive.

Reads the gzipped JSONL day files written by the aegis recorder
(`hl_YYYYMMDD.jsonl.gz`) and exposes, per coin, the L2 depth-book
snapshots and the trade tape in the project's canonical conventions.

Frame formats (verified against the recorded data on 2026-06-12; see also
`data/README.md`):

- `l2Book`: full snapshot, 20 levels per side.
    {"channel":"l2Book","data":{"coin","time"(ms),"levels":[bids, asks]}}
  each level {"px":str,"sz":str,"n":int}; bids descending, asks ascending.
- `trades`: array of fills since the last frame.
    {"channel":"trades","data":[{"coin","side","px","sz","time"(ms),...}]}
  `side` is the aggressor: "B" = taker buy, "A" = taker sell.
- `bbo`: event-driven best bid/offer (recorded since 2026-06-25; verified
  against real data 2026-07-02).
    {"channel":"bbo","data":{"coin","time"(ms),"bbo":[bid, ask]}}
  each side {"px":str,"sz":str,"n":int}; emitted on BBO change only, so the
  stream is an event clock (sub-100 ms in bursts), not a polling clock.
  Days recorded before 2026-06-25 contain no bbo frames.

Units: aegis `time` is Unix milliseconds, while the rest of the package uses
microseconds. The loader multiplies by 1000 on the way in, so every timestamp
downstream is in microseconds. Trade `side` is mapped "B" -> "buy" and
"A" -> "sell", the taker side.

`.partial.gz` files are ignored (rotation-bug fragments; the full day is
in the plain `hl_YYYYMMDD.jsonl.gz`). The 2026-05-04 split day has a
`.late.jsonl.gz` companion that callers should pass alongside the main
file for full coverage.
"""

from __future__ import annotations

import glob
import gzip
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

MS_TO_US = 1000


@dataclass
class BookSnapshots:
    """Per-coin L2 depth snapshots as fixed-width NaN-padded arrays.

    ts: (n,) int64 microseconds, sorted ascending.
    bid_px/bid_sz/bid_n and ask_px/ask_sz/ask_n: (n, max_levels) float64,
    NaN-padded where a snapshot had fewer than max_levels on a side.
    """

    ts: np.ndarray
    bid_px: np.ndarray
    bid_sz: np.ndarray
    bid_n: np.ndarray
    ask_px: np.ndarray
    ask_sz: np.ndarray
    ask_n: np.ndarray

    def __len__(self) -> int:
        return len(self.ts)

    def index_at(self, t_us: int) -> int:
        """Index of the latest snapshot at or before t_us, or -1 if none."""
        return int(np.searchsorted(self.ts, t_us, side="right")) - 1

    def mid_at(self, t_us: int) -> float:
        """Best-bid/best-ask mid at or before t_us (NaN if unavailable)."""
        i = self.index_at(t_us)
        if i < 0:
            return float("nan")
        return float((self.bid_px[i, 0] + self.ask_px[i, 0]) / 2.0)

    def book_levels_df(self, i: int) -> pl.DataFrame:
        """Return snapshot i as a long (side, price, size) frame.

        NaN-padded rows are dropped; the result can go straight to
        `PDBookConstruction.compute` or `PDBookConstruction.cloud`.
        """
        bp, bs = self.bid_px[i], self.bid_sz[i]
        ap, as_ = self.ask_px[i], self.ask_sz[i]
        bok = np.isfinite(bp)
        aok = np.isfinite(ap)
        sides = ["bid"] * int(bok.sum()) + ["ask"] * int(aok.sum())
        price = np.concatenate([bp[bok], ap[aok]])
        size = np.concatenate([bs[bok], as_[aok]])
        return pl.DataFrame({"side": sides, "price": price, "size": size})


@dataclass
class AegisLoader:
    """Reads aegis Hyperliquid day files from `root`."""

    root: Path
    max_levels: int = 20

    def day_files(self, start: str | None = None, end: str | None = None) -> list[Path]:
        """List the full (non-partial) day files, sorted.

        Optionally filtered to the inclusive [start, end] YYYYMMDD range; `.late`
        companion files are included.
        """
        out: list[Path] = []
        for p in sorted(glob.glob(str(self.root / "hl_*.jsonl.gz"))):
            name = Path(p).name
            if name.endswith(".partial.gz"):
                continue
            tag = name[3:11]  # hl_YYYYMMDD...
            if start and tag < start:
                continue
            if end and tag > end:
                continue
            out.append(Path(p))
        return out

    def iter_frames(self, files: list[Path]) -> Iterator[dict]:
        """Yield the decoded JSON frames of `files`, skipping truncated lines."""
        for fp in files:
            with gzip.open(fp, "rt", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError:
                            continue  # tolerate a truncated tail line

    def _book_frames(self, files: list[Path], coin: str):
        """Yield (data_dict, bids, asks) for valid l2Book frames of `coin`."""
        for fr in self.iter_frames(files):
            if fr.get("channel") != "l2Book":
                continue
            d = fr["data"]
            if d.get("coin") != coin:
                continue
            levels = d.get("levels")
            if not levels or len(levels) != 2:
                continue
            bids, asks = levels[0], levels[1]
            if not bids or not asks:
                continue
            yield d, bids, asks

    def load_book_snapshots(
        self, files: list[Path], coin: str, dtype: type = np.float64
    ) -> BookSnapshots:
        """Load the L2 snapshots of `coin`, sorted by timestamp.

        Two passes fill preallocated arrays without a Python-list intermediate, so
        peak memory is just the final arrays. Pass ``dtype=np.float32`` to halve
        memory for multi-week spans.
        """
        L = self.max_levels
        # pass 1: count matching frames so we can preallocate exactly
        n = sum(1 for _ in self._book_frames(files, coin))
        if n == 0:
            empty = np.empty((0, L), dtype=dtype)
            return BookSnapshots(
                np.empty(0, dtype=np.int64), empty, empty, empty, empty, empty, empty
            )

        ts = np.empty(n, dtype=np.int64)
        bid_px = np.full((n, L), np.nan, dtype=dtype)
        bid_sz = np.full((n, L), np.nan, dtype=dtype)
        bid_n = np.full((n, L), np.nan, dtype=dtype)
        ask_px = np.full((n, L), np.nan, dtype=dtype)
        ask_sz = np.full((n, L), np.nan, dtype=dtype)
        ask_n = np.full((n, L), np.nan, dtype=dtype)

        def fill(px_row, sz_row, n_row, side_levels) -> None:
            for j, x in enumerate(side_levels[:L]):
                px_row[j] = float(x["px"])
                sz_row[j] = float(x["sz"])
                n_row[j] = float(x.get("n", np.nan))

        # pass 2: fill the preallocated arrays
        for i, (d, bids, asks) in enumerate(self._book_frames(files, coin)):
            ts[i] = int(d["time"]) * MS_TO_US
            fill(bid_px[i], bid_sz[i], bid_n[i], bids)
            fill(ask_px[i], ask_sz[i], ask_n[i], asks)

        # reorder only if not already time-sorted; reorder one array at a time
        # (reassigning frees the source) to keep the transient copy to one array
        if n > 1 and not bool(np.all(ts[1:] >= ts[:-1])):
            order = np.argsort(ts, kind="mergesort")
            ts = ts[order]
            bid_px = bid_px[order]
            bid_sz = bid_sz[order]
            bid_n = bid_n[order]
            ask_px = ask_px[order]
            ask_sz = ask_sz[order]
            ask_n = ask_n[order]

        return BookSnapshots(
            ts=ts,
            bid_px=bid_px,
            bid_sz=bid_sz,
            bid_n=bid_n,
            ask_px=ask_px,
            ask_sz=ask_sz,
            ask_n=ask_n,
        )

    def load_bbo(self, files: list[Path], coin: str) -> pl.DataFrame:
        """Load the `bbo` channel frames of `coin`, sorted by time.

        The columns are timestamp (µs), ticker, bid_price, bid_amount, ask_price
        and ask_amount, so the feature code does not depend on the loader. Frames
        with a missing side are skipped. Day files from before 2026-06-25 contain
        no bbo frames and give an empty frame.
        """
        ts_l: list[int] = []
        bp_l: list[float] = []
        bs_l: list[float] = []
        ap_l: list[float] = []
        as_l: list[float] = []
        for fp in files:
            with gzip.open(fp, "rt", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        fr = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if fr.get("channel") != "bbo":
                        continue
                    d = fr["data"]
                    if d.get("coin") != coin:
                        continue
                    bbo = d.get("bbo")
                    if not bbo or len(bbo) != 2 or not bbo[0] or not bbo[1]:
                        continue
                    ts_l.append(int(d["time"]) * MS_TO_US)
                    bp_l.append(float(bbo[0]["px"]))
                    bs_l.append(float(bbo[0]["sz"]))
                    ap_l.append(float(bbo[1]["px"]))
                    as_l.append(float(bbo[1]["sz"]))

        if not ts_l:
            return pl.DataFrame(
                schema={
                    "timestamp": pl.Int64,
                    "ticker": pl.Utf8,
                    "bid_price": pl.Float64,
                    "bid_amount": pl.Float64,
                    "ask_price": pl.Float64,
                    "ask_amount": pl.Float64,
                }
            )
        df = pl.DataFrame(
            {
                "timestamp": np.asarray(ts_l, dtype=np.int64),
                "ticker": [f"hl:{coin.lower()}"] * len(ts_l),
                "bid_price": np.asarray(bp_l, dtype=np.float64),
                "bid_amount": np.asarray(bs_l, dtype=np.float64),
                "ask_price": np.asarray(ap_l, dtype=np.float64),
                "ask_amount": np.asarray(as_l, dtype=np.float64),
            }
        )
        return df.sort("timestamp")

    def load_bbo_and_trades(
        self, files: list[Path], coin: str
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Load one coin's BBO and trades in a single pass over the archive.

        For day-at-a-time preparation. Reading both registered channels
        together halves decompression and JSON parsing compared with two loader
        calls, while keeping memory bounded to that day.
        """
        bbo_ts: list[int] = []
        bid_px: list[float] = []
        bid_sz: list[float] = []
        ask_px: list[float] = []
        ask_sz: list[float] = []
        trade_ts: list[int] = []
        trade_px: list[float] = []
        trade_amount: list[float] = []
        trade_buy: list[bool] = []
        for fp in files:
            with gzip.open(fp, "rt", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        frame = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    channel = frame.get("channel")
                    data = frame.get("data")
                    if channel == "bbo" and isinstance(data, dict):
                        if data.get("coin") != coin:
                            continue
                        bbo = data.get("bbo")
                        if not bbo or len(bbo) != 2 or not bbo[0] or not bbo[1]:
                            continue
                        try:
                            timestamp = int(data["time"]) * MS_TO_US
                            current_bid_px = float(bbo[0]["px"])
                            current_bid_sz = float(bbo[0]["sz"])
                            current_ask_px = float(bbo[1]["px"])
                            current_ask_sz = float(bbo[1]["sz"])
                        except (KeyError, TypeError, ValueError):
                            continue
                        bbo_ts.append(timestamp)
                        bid_px.append(current_bid_px)
                        bid_sz.append(current_bid_sz)
                        ask_px.append(current_ask_px)
                        ask_sz.append(current_ask_sz)
                    elif channel == "trades" and isinstance(data, list):
                        for trade in data:
                            if trade.get("coin") != coin:
                                continue
                            try:
                                timestamp = int(trade["time"]) * MS_TO_US
                                price = float(trade["px"])
                                amount = float(trade["sz"])
                                is_buy = trade["side"] == "B"
                            except (KeyError, TypeError, ValueError):
                                continue
                            trade_ts.append(timestamp)
                            trade_px.append(price)
                            trade_amount.append(amount)
                            trade_buy.append(is_buy)

        ticker = f"hl:{coin.lower()}"
        bbo_schema = {
            "timestamp": pl.Int64,
            "ticker": pl.Utf8,
            "bid_price": pl.Float64,
            "bid_amount": pl.Float64,
            "ask_price": pl.Float64,
            "ask_amount": pl.Float64,
        }
        if bbo_ts:
            bbo_frame = pl.DataFrame(
                {
                    "timestamp": np.asarray(bbo_ts, dtype=np.int64),
                    "ticker": [ticker] * len(bbo_ts),
                    "bid_price": np.asarray(bid_px, dtype=np.float64),
                    "bid_amount": np.asarray(bid_sz, dtype=np.float64),
                    "ask_price": np.asarray(ask_px, dtype=np.float64),
                    "ask_amount": np.asarray(ask_sz, dtype=np.float64),
                }
            ).sort("timestamp")
        else:
            bbo_frame = pl.DataFrame(schema=bbo_schema)

        trade_schema = {
            "timestamp": pl.Int64,
            "ticker": pl.Utf8,
            "side": pl.Utf8,
            "price": pl.Float64,
            "amount": pl.Float64,
        }
        if trade_ts:
            trade_frame = pl.DataFrame(
                {
                    "timestamp": np.asarray(trade_ts, dtype=np.int64),
                    "ticker": [ticker] * len(trade_ts),
                    "side": ["buy" if value else "sell" for value in trade_buy],
                    "price": np.asarray(trade_px, dtype=np.float64),
                    "amount": np.asarray(trade_amount, dtype=np.float64),
                }
            ).sort("timestamp")
        else:
            trade_frame = pl.DataFrame(schema=trade_schema)
        return bbo_frame, trade_frame

    def load_trades(self, files: list[Path], coin: str) -> pl.DataFrame:
        """Load the trades of `coin`, sorted by time.

        The columns are timestamp (µs), ticker, side, price and amount; `side` is
        the taker side ("B" -> "buy", "A" -> "sell"). One small numpy array per
        file, concatenated once, keeps peak memory to the final arrays plus one
        transient copy, so the full archive fits in memory.
        """
        ts_parts: list[np.ndarray] = []
        px_parts: list[np.ndarray] = []
        amt_parts: list[np.ndarray] = []
        buy_parts: list[np.ndarray] = []
        for fp in files:
            f_ts: list[int] = []
            f_px: list[float] = []
            f_amt: list[float] = []
            f_buy: list[bool] = []
            with gzip.open(fp, "rt", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        fr = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if fr.get("channel") != "trades":
                        continue
                    for t in fr["data"]:
                        if t.get("coin") != coin:
                            continue
                        f_ts.append(int(t["time"]) * MS_TO_US)
                        f_px.append(float(t["px"]))
                        f_amt.append(float(t["sz"]))
                        f_buy.append(t["side"] == "B")
            if f_ts:
                ts_parts.append(np.asarray(f_ts, dtype=np.int64))
                px_parts.append(np.asarray(f_px, dtype=np.float64))
                amt_parts.append(np.asarray(f_amt, dtype=np.float64))
                buy_parts.append(np.asarray(f_buy, dtype=bool))

        empty_schema = {
            "timestamp": pl.Int64,
            "ticker": pl.Utf8,
            "side": pl.Utf8,
            "price": pl.Float64,
            "amount": pl.Float64,
        }
        if not ts_parts:
            return pl.DataFrame(schema=empty_schema)

        ts = np.concatenate(ts_parts)
        px = np.concatenate(px_parts)
        amt = np.concatenate(amt_parts)
        buy = np.concatenate(buy_parts)
        del ts_parts, px_parts, amt_parts, buy_parts

        df = pl.DataFrame({"timestamp": ts, "price": px, "amount": amt, "is_buy": buy})
        df = df.with_columns(
            pl.lit(f"hl:{coin.lower()}").alias("ticker"),
            pl.when(pl.col("is_buy"))
            .then(pl.lit("buy"))
            .otherwise(pl.lit("sell"))
            .alias("side"),
        ).select(["timestamp", "ticker", "side", "price", "amount"])
        return df.sort("timestamp")


def missing_archive_files(files: list[Path], days: list[str]) -> list[str]:
    """List required archive components absent from the selected day files.

    May 4, 2026 was split into a main file and a late companion. Presence of
    either component alone does not establish complete day coverage. This
    checks file membership only; use the raw manifest to verify contents.
    """
    required = {f"hl_{day}.jsonl.gz" for day in days}
    if "20260504" in days:
        required.add("hl_20260504.late.jsonl.gz")
    return sorted(required - {Path(path).name for path in files})
