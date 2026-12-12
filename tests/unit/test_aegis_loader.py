"""Hand-checked parsing of the aegis Hyperliquid JSONL format."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from tda_reversals.data.aegis_loader import MS_TO_US, AegisLoader


def _write_day(path: Path, frames: list[dict]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for fr in frames:
            f.write(json.dumps(fr) + "\n")


def _book(coin: str, t_ms: int, bids, asks) -> dict:
    return {
        "channel": "l2Book",
        "data": {
            "coin": coin,
            "time": t_ms,
            "levels": [
                [{"px": str(p), "sz": str(s), "n": n} for p, s, n in bids],
                [{"px": str(p), "sz": str(s), "n": n} for p, s, n in asks],
            ],
        },
    }


def _trades(coin: str, fills: list[tuple[int, str, float, float]]) -> dict:
    return {
        "channel": "trades",
        "data": [
            {
                "coin": coin,
                "side": sd,
                "px": str(px),
                "sz": str(sz),
                "time": t,
                "tid": i,
            }
            for i, (t, sd, px, sz) in enumerate(fills)
        ],
    }


def test_book_snapshots_ms_to_us_and_levels(tmp_path: Path) -> None:
    day = tmp_path / "hl_20260601.jsonl.gz"
    _write_day(
        day,
        [
            _book(
                "BTC",
                1000,
                [(100.0, 2.0, 3), (99.0, 1.0, 2)],
                [(101.0, 4.0, 5), (102.0, 1.0, 1)],
            ),
            _book(
                "ETH", 1000, [(50.0, 9.0, 9)], [(51.0, 9.0, 9)]
            ),  # other coin ignored
            _book("BTC", 2000, [(100.5, 1.0, 1)], [(101.5, 1.0, 1)]),
        ],
    )
    loader = AegisLoader(root=tmp_path, max_levels=20)
    snaps = loader.load_book_snapshots([day], "BTC")
    assert len(snaps) == 2
    # ms -> us
    assert snaps.ts.tolist() == [1000 * MS_TO_US, 2000 * MS_TO_US]
    # best bid/ask of first snapshot
    assert snaps.bid_px[0, 0] == 100.0
    assert snaps.ask_px[0, 0] == 101.0
    assert snaps.bid_n[0, 0] == 3.0
    # mid at t between the two snapshots uses the earlier one
    assert snaps.mid_at(1500 * MS_TO_US) == (100.0 + 101.0) / 2
    assert snaps.mid_at(5_000 * MS_TO_US) == (100.5 + 101.5) / 2
    assert np.isnan(snaps.mid_at(0))  # before first snapshot


def test_book_levels_df_drops_padding(tmp_path: Path) -> None:
    day = tmp_path / "hl_20260601.jsonl.gz"
    _write_day(
        day, [_book("BTC", 1000, [(100.0, 2.0, 3), (99.0, 1.0, 2)], [(101.0, 4.0, 5)])]
    )
    snaps = AegisLoader(root=tmp_path).load_book_snapshots([day], "BTC")
    df = snaps.book_levels_df(0)
    # 2 bids + 1 ask = 3 real levels, no NaN padding rows
    assert len(df) == 3
    assert set(df["side"].to_list()) == {"bid", "ask"}
    assert df["price"].is_finite().all()


def test_trades_side_mapping_and_us(tmp_path: Path) -> None:
    day = tmp_path / "hl_20260601.jsonl.gz"
    _write_day(
        day,
        [
            _trades("BTC", [(1000, "B", 100.0, 0.5), (1100, "A", 99.0, 0.3)]),
            _trades("ETH", [(1000, "B", 50.0, 1.0)]),  # ignored for BTC
        ],
    )
    df = AegisLoader(root=tmp_path).load_trades([day], "BTC")
    assert df["timestamp"].to_list() == [1000 * MS_TO_US, 1100 * MS_TO_US]
    assert df["side"].to_list() == ["buy", "sell"]  # B->buy, A->sell
    assert df["ticker"].to_list() == ["hl:btc", "hl:btc"]
    assert df["price"].to_list() == [100.0, 99.0]


def test_day_files_excludes_partial(tmp_path: Path) -> None:
    (tmp_path / "hl_20260601.jsonl.gz").write_bytes(b"")
    (tmp_path / "hl_20260601.partial.gz").write_bytes(b"")
    (tmp_path / "hl_20260602.jsonl.gz").write_bytes(b"")
    files = AegisLoader(root=tmp_path).day_files()
    names = [f.name for f in files]
    assert names == ["hl_20260601.jsonl.gz", "hl_20260602.jsonl.gz"]
    assert all("partial" not in n for n in names)


def test_day_files_date_range(tmp_path: Path) -> None:
    for tag in ("20260601", "20260605", "20260610"):
        (tmp_path / f"hl_{tag}.jsonl.gz").write_bytes(b"")
    files = AegisLoader(root=tmp_path).day_files(start="20260603", end="20260608")
    assert [f.name for f in files] == ["hl_20260605.jsonl.gz"]
