#!/usr/bin/env python3
"""Record Hyperliquid l2Book, trades and bbo frames as UTF-8 NDJSON.

The archive's l2Book cadence slowed from about 538 ms to about 5 s around
2026-06-13; the cause has not been established. The bbo subscription was added
on 2026-06-25 to capture top-of-book updates separately. Per-channel counts
help detect subsequent changes in the recorded cadence.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import signal
import sys

WS_URL = "wss://api.hyperliquid.xyz/ws"
RETRY_INITIAL_S = 1.0
RETRY_MAX_S = 30.0


async def record(coins, out_path, duration_s):
    """Append payload frames, reconnecting after transient transport failures.

    Parameters
    ----------
    coins : iterable of str
        Symbols to subscribe to on every connection.
    out_path : path-like
        Append-only UTF-8 NDJSON file. Its parent directory must exist.
    duration_s : float or None
        Nonnegative, finite duration including connecting and retry waits.
        None records until cancelled; zero does not connect.

    Notes
    -----
    Retry waits double from one second to at most 30 seconds, resetting after
    a payload frame. Retries continue until the deadline or cancellation.
    All three subscriptions are restored after reconnecting, but frames lost
    during a disconnect cannot be recovered. Socket cleanup may take up to
    the five-second close timeout after the recording deadline.
    """
    import websockets
    from websockets.asyncio.client import process_exception
    from websockets.exceptions import ConnectionClosed

    if duration_s is not None:
        if not math.isfinite(duration_s) or duration_s < 0:
            raise ValueError("duration_s must be finite and nonnegative, or None")
        if duration_s == 0:
            return
    coins = tuple(coins)
    loop = asyncio.get_running_loop()
    t_start = t_last = loop.time()
    retry_delay = RETRY_INITIAL_S
    n_payload = n_meta = 0
    per_ch: dict[str, int] = {}
    deadline = asyncio.timeout(duration_s)
    with open(out_path, "a", encoding="utf-8", buffering=1) as fout:
        try:
            async with deadline:
                while True:
                    print(f"[rec] connecting to {WS_URL}", file=sys.stderr)
                    try:
                        ws = await websockets.connect(
                            WS_URL,
                            ping_interval=30,
                            ping_timeout=20,
                            max_size=2**24,
                            open_timeout=10,
                            close_timeout=5,
                        )
                    except Exception as exc:
                        # Only connection setup errors are classified here. Disk
                        # errors and programming errors in the reader propagate.
                        if process_exception(exc) is not None:
                            raise
                        print(f"[rec] connection failed: {exc}", file=sys.stderr)
                    else:
                        try:
                            for coin in coins:
                                for channel in ("l2Book", "trades", "bbo"):
                                    await ws.send(
                                        json.dumps(
                                            {
                                                "method": "subscribe",
                                                "subscription": {
                                                    "type": channel,
                                                    "coin": coin,
                                                },
                                            }
                                        )
                                    )
                                print(
                                    f"[rec] subscribed {coin} (l2Book, trades, bbo)",
                                    file=sys.stderr,
                                )
                            async for raw in ws:
                                if isinstance(raw, bytes):
                                    raw = raw.decode("utf-8", errors="replace")
                                try:
                                    msg = json.loads(raw)
                                except json.JSONDecodeError:
                                    continue
                                if not isinstance(msg, dict):
                                    continue
                                ch = msg.get("channel")
                                if ch in ("l2Book", "trades", "bbo"):
                                    fout.write(raw.rstrip("\n") + "\n")
                                    n_payload += 1
                                    per_ch[ch] = per_ch.get(ch, 0) + 1
                                    retry_delay = RETRY_INITIAL_S
                                else:
                                    n_meta += 1
                                now = loop.time()
                                if now - t_last > 30:
                                    rate = n_payload / max(now - t_start, 1e-9)
                                    print(
                                        f"[rec] {n_payload} frames "
                                        f"({rate:.1f}/s, meta={n_meta}, "
                                        f"per_ch={per_ch}, "
                                        f"elapsed={now - t_start:.0f}s)",
                                        file=sys.stderr,
                                    )
                                    t_last = now
                        except ConnectionClosed as exc:
                            print(f"[rec] disconnected: {exc}", file=sys.stderr)
                        finally:
                            await ws.close()
                    print(f"[rec] retrying in {retry_delay:g}s", file=sys.stderr)
                    await asyncio.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, RETRY_MAX_S)
        except TimeoutError:
            if not deadline.expired():
                raise
            print("[rec] duration limit reached", file=sys.stderr)


def main():
    """Parse the command line and run the recorder until done or interrupted."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", default="BTC")
    ap.add_argument("--out", required=True)
    ap.add_argument("--duration_minutes", type=float, default=None)
    args = ap.parse_args()
    coins = [c.strip() for c in args.coins.split(",") if c.strip()]
    duration_s = (
        args.duration_minutes * 60 if args.duration_minutes is not None else None
    )
    if duration_s is not None and (not math.isfinite(duration_s) or duration_s < 0):
        ap.error("--duration_minutes must be finite and nonnegative")

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    recording = loop.create_task(record(coins, args.out, duration_s))
    previous_handlers = {}

    def stop(*_):
        loop.call_soon_threadsafe(recording.cancel)

    try:
        # signal.signal also works with Windows event loops. Restore the caller's
        # handlers below, and cancel only the recorder task we own.
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[sig] = signal.signal(sig, stop)
        try:
            loop.run_until_complete(recording)
        except (asyncio.CancelledError, KeyboardInterrupt):
            print("[rec] interrupted", file=sys.stderr)
    finally:
        for sig, previous in previous_handlers.items():
            signal.signal(sig, previous)
        if not recording.done():
            recording.cancel()
        loop.run_until_complete(asyncio.gather(recording, return_exceptions=True))
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()
        asyncio.set_event_loop(None)


if __name__ == "__main__":
    main()
