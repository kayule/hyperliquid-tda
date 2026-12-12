"""Hand-checked parsing of the aegis `bbo` channel (recorded since 2026-06-25)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import polars as pl

from tda_reversals.data.aegis_loader import MS_TO_US, AegisLoader


def _write_day(path: Path, frames: list[dict]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for fr in frames:
            f.write(json.dumps(fr) + "\n")


def _bbo(coin: str, t_ms: int, bid, ask) -> dict:
    def side(x):
        if x is None:
            return None
        p, s, n = x
        return {"px": str(p), "sz": str(s), "n": n}

    return {
        "channel": "bbo",
        "data": {"coin": coin, "time": t_ms, "bbo": [side(bid), side(ask)]},
    }


def test_bbo_parsing_ms_to_us_and_schema(tmp_path: Path) -> None:
    day = tmp_path / "hl_20260626.jsonl.gz"
    _write_day(
        day,
        [
            _bbo("BTC", 2000, (100.5, 2.0, 3), (101.0, 4.0, 5)),  # out of order
            _bbo("ETH", 1000, (50.0, 9.0, 9), (51.0, 9.0, 9)),  # other coin ignored
            _bbo("BTC", 1000, (100.0, 1.0, 1), (100.5, 1.5, 2)),
            {
                "channel": "l2Book",
                "data": {"coin": "BTC", "time": 1500, "levels": [[], []]},
            },
        ],
    )
    df = AegisLoader(root=tmp_path).load_bbo([day], "BTC")
    assert df["timestamp"].to_list() == [1000 * MS_TO_US, 2000 * MS_TO_US]  # sorted, us
    assert df["ticker"].to_list() == ["hl:btc", "hl:btc"]
    assert df["bid_price"].to_list() == [100.0, 100.5]
    assert df["ask_price"].to_list() == [100.5, 101.0]
    assert df["bid_amount"].to_list() == [1.0, 2.0]
    assert df["ask_amount"].to_list() == [1.5, 4.0]
    # schema matches the canonical BBO column set
    assert df.columns == [
        "timestamp",
        "ticker",
        "bid_price",
        "bid_amount",
        "ask_price",
        "ask_amount",
    ]


def test_bbo_skips_one_sided_and_malformed(tmp_path: Path) -> None:
    day = tmp_path / "hl_20260626.jsonl.gz"
    with gzip.open(day, "wt", encoding="utf-8") as f:
        f.write(json.dumps(_bbo("BTC", 1000, (100.0, 1.0, 1), (100.5, 1.0, 1))) + "\n")
        f.write(
            json.dumps(_bbo("BTC", 2000, None, (101.0, 1.0, 1))) + "\n"
        )  # one-sided
        f.write("{truncated json\n")
        f.write(json.dumps(_bbo("BTC", 3000, (100.2, 1.0, 1), (100.7, 1.0, 1))) + "\n")
    df = AegisLoader(root=tmp_path).load_bbo([day], "BTC")
    assert df["timestamp"].to_list() == [1000 * MS_TO_US, 3000 * MS_TO_US]


def test_bbo_empty_on_pre_bbo_day(tmp_path: Path) -> None:
    day = tmp_path / "hl_20260601.jsonl.gz"
    _write_day(
        day,
        [
            {
                "channel": "trades",
                "data": [
                    {"coin": "BTC", "side": "B", "px": "100", "sz": "1", "time": 1000}
                ],
            }
        ],
    )
    df = AegisLoader(root=tmp_path).load_bbo([day], "BTC")
    assert len(df) == 0
    assert df.schema["timestamp"] == pl.Int64
    assert df.columns == [
        "timestamp",
        "ticker",
        "bid_price",
        "bid_amount",
        "ask_price",
        "ask_amount",
    ]


def test_combined_loader_matches_individual_channel_loaders(tmp_path: Path) -> None:
    day = tmp_path / "hl_20260626.jsonl.gz"
    _write_day(
        day,
        [
            _bbo("BTC", 2000, (100.5, 2.0, 3), (101.0, 4.0, 5)),
            {
                "channel": "trades",
                "data": [
                    {
                        "coin": "BTC",
                        "side": "B",
                        "px": "100.8",
                        "sz": "2",
                        "time": 1500,
                    },
                    {"coin": "ETH", "side": "A", "px": "50", "sz": "1", "time": 1500},
                ],
            },
            _bbo("BTC", 1000, (100.0, 1.0, 1), (100.5, 1.5, 2)),
        ],
    )
    loader = AegisLoader(root=tmp_path)
    combined_bbo, combined_trades = loader.load_bbo_and_trades([day], "BTC")
    assert combined_bbo.equals(loader.load_bbo([day], "BTC"))
    assert combined_trades.equals(loader.load_trades([day], "BTC"))
