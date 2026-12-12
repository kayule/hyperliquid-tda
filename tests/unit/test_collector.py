"""Offline lifecycle tests for the Hyperliquid recorder."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path

import pytest

websockets = pytest.importorskip("websockets")
_spec = importlib.util.spec_from_file_location(
    "record_hyperliquid",
    Path(__file__).resolve().parents[2] / "collector" / "record_hyperliquid.py",
)
recorder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(recorder)


class FakeSocket:
    def __init__(self, frames=(), *, silent=False, send_error=None):
        self.frames = iter(frames)
        self.silent = silent
        self.send_error = send_error
        self.sent = []
        self.closed = False

    async def send(self, raw):
        if self.send_error is not None:
            raise self.send_error
        self.sent.append(json.loads(raw))

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            frame = next(self.frames)
        except StopIteration:
            if self.silent:
                await asyncio.Event().wait()
            raise StopAsyncIteration from None
        if isinstance(frame, Exception):
            raise frame
        return frame

    async def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    async def unexpected_connection(*args, **kwargs):
        pytest.fail("A collector test attempted an unmocked connection")

    monkeypatch.setattr(websockets, "connect", unexpected_connection)


def test_reconnect_restores_subscriptions_and_appends_utf8(monkeypatch, tmp_path):
    raw = json.dumps({"channel": "bbo", "data": "µBTC"}, ensure_ascii=False)
    second_raw = '{"channel":"trades","data":[]}'
    first = FakeSocket(["bad json", "[]", '{"channel":"pong"}', raw.encode()])
    second = FakeSocket([second_raw], silent=True)
    sockets = iter([first, second])
    delays = []
    real_sleep = asyncio.sleep

    async def connect(*args, **kwargs):
        assert kwargs["open_timeout"] == 10
        assert kwargs["close_timeout"] == 5
        return next(sockets)

    async def sleep(delay):
        delays.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(websockets, "connect", connect)
    monkeypatch.setattr(recorder.asyncio, "sleep", sleep)
    output = tmp_path / "frames.jsonl"
    output.write_text("existing\n", encoding="utf-8")
    # A generator must be materialized once so reconnects retain its symbols.
    asyncio.run(recorder.record(iter(["BTC", "ETH"]), output, 0.05))
    expected = [
        {"method": "subscribe", "subscription": {"type": channel, "coin": coin}}
        for coin in ("BTC", "ETH")
        for channel in ("l2Book", "trades", "bbo")
    ]
    assert first.sent == second.sent == expected
    assert first.closed and second.closed
    assert delays == [1.0]
    assert output.read_text(encoding="utf-8") == f"existing\n{raw}\n{second_raw}\n"


class StopRetry(Exception):
    pass


def test_exponential_backoff_is_capped(monkeypatch, tmp_path):
    delays = []
    attempts = 0

    async def connect(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        raise OSError("offline")

    async def sleep(delay):
        delays.append(delay)
        if len(delays) == 8:
            raise StopRetry

    monkeypatch.setattr(websockets, "connect", connect)
    monkeypatch.setattr(recorder.asyncio, "sleep", sleep)
    with pytest.raises(StopRetry):
        asyncio.run(recorder.record(["BTC"], tmp_path / "frames", None))
    assert attempts == 8
    assert delays == [1, 2, 4, 8, 16, 30, 30, 30]


def test_payload_resets_backoff(monkeypatch, tmp_path):
    socket = FakeSocket(['{"channel":"l2Book","data":{}}'])
    outcomes = iter([OSError("offline"), OSError("offline"), socket])
    delays = []

    async def connect(*args, **kwargs):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def sleep(delay):
        delays.append(delay)
        if len(delays) == 3:
            raise StopRetry

    monkeypatch.setattr(websockets, "connect", connect)
    monkeypatch.setattr(recorder.asyncio, "sleep", sleep)
    with pytest.raises(StopRetry):
        asyncio.run(recorder.record(["BTC"], tmp_path / "frames", None))
    assert delays == [1, 2, 1]
    assert socket.closed


@pytest.mark.parametrize("phase", ["connect", "subscribe", "receive", "backoff"])
@pytest.mark.parametrize("cancel", [False, True], ids=["deadline", "cancellation"])
def test_deadline_and_cancellation_cover_every_wait(
    monkeypatch, tmp_path, phase, cancel
):
    async def scenario():
        started = asyncio.Event()
        socket = FakeSocket(silent=True)

        async def send(raw):
            if phase == "subscribe":
                started.set()
                await asyncio.Event().wait()
            if phase == "receive":
                started.set()

        socket.send = send

        async def connect(*args, **kwargs):
            if phase in ("connect", "backoff"):
                started.set()
            if phase == "connect":
                await asyncio.Event().wait()
            if phase == "backoff":
                raise OSError("offline")
            return socket

        monkeypatch.setattr(websockets, "connect", connect)
        unrelated = asyncio.create_task(asyncio.Event().wait())
        recording = asyncio.create_task(
            recorder.record(["BTC"], tmp_path / "frames", None if cancel else 0.05)
        )
        try:
            await asyncio.wait_for(started.wait(), 1)
            if cancel:
                recording.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(recording, 1)
            else:
                await asyncio.wait_for(recording, 1)
            assert not unrelated.done()
            assert socket.closed == (phase in ("subscribe", "receive"))
            # The output handle must be closed before returning or propagating.
            (tmp_path / "frames").unlink()
        finally:
            recording.cancel()
            unrelated.cancel()
            await asyncio.gather(recording, unrelated, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("on_send", [False, True])
def test_transport_close_reconnects(monkeypatch, tmp_path, on_send):
    from websockets.exceptions import ConnectionClosedError

    error = ConnectionClosedError(None, None)
    first = FakeSocket(send_error=error) if on_send else FakeSocket([error])
    second = FakeSocket(silent=True)
    sockets = iter([first, second])
    real_sleep = asyncio.sleep

    async def connect(*args, **kwargs):
        return next(sockets)

    async def sleep(delay):
        await real_sleep(0)

    monkeypatch.setattr(websockets, "connect", connect)
    monkeypatch.setattr(recorder.asyncio, "sleep", sleep)
    asyncio.run(recorder.record(["BTC"], tmp_path / "frames", 0.05))
    assert first.closed and second.closed
    assert len(second.sent) == 3


def test_disk_failure_is_not_retried(monkeypatch, tmp_path):
    socket = FakeSocket(['{"channel":"trades"}'])
    attempts = 0

    class BrokenOutput:
        def write(self, text):
            raise OSError("disk full")

    def open_output(*args, **kwargs):
        assert kwargs["encoding"] == "utf-8"
        return nullcontext(BrokenOutput())

    async def connect(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        return socket

    monkeypatch.setattr(recorder, "open", open_output, raising=False)
    monkeypatch.setattr(websockets, "connect", connect)
    with pytest.raises(OSError, match="disk full"):
        asyncio.run(recorder.record(["BTC"], tmp_path / "frames", 1))
    assert attempts == 1
    assert socket.closed


def test_fatal_connect_error_is_not_retried(monkeypatch, tmp_path):
    async def connect(*args, **kwargs):
        raise ValueError("bad connection configuration")

    monkeypatch.setattr(websockets, "connect", connect)
    with pytest.raises(ValueError, match="bad connection configuration"):
        asyncio.run(recorder.record(["BTC"], tmp_path / "frames", 1))


@pytest.mark.parametrize("duration", [-1, float("nan"), float("inf")])
def test_invalid_duration_rejected_before_connecting(tmp_path, duration):
    with pytest.raises(ValueError, match="duration_s"):
        asyncio.run(recorder.record(["BTC"], tmp_path / "frames", duration))
    assert not (tmp_path / "frames").exists()


def test_zero_duration_does_not_connect_or_create_file(tmp_path):
    asyncio.run(recorder.record(["BTC"], tmp_path / "frames", 0))
    assert not (tmp_path / "frames").exists()


def test_main_signal_cancels_only_recorder_and_restores_handlers(monkeypatch, tmp_path):
    handlers = {}
    original_handlers = {
        sig: object() for sig in (recorder.signal.SIGINT, recorder.signal.SIGTERM)
    }
    handlers.update(original_handlers)
    unrelated_survived = []
    cleaned_up = []

    def install_handler(sig, callback):
        previous = handlers[sig]
        handlers[sig] = callback
        return previous

    async def record(coins, out_path, duration_s):
        unrelated = asyncio.create_task(asyncio.Event().wait())
        try:
            handlers[recorder.signal.SIGTERM]()
            await asyncio.Event().wait()
        finally:
            unrelated_survived.append(not unrelated.done())
            unrelated.cancel()
            await asyncio.gather(unrelated, return_exceptions=True)
            cleaned_up.append(True)

    monkeypatch.setattr(recorder.signal, "signal", install_handler)
    monkeypatch.setattr(recorder, "record", record)
    monkeypatch.setattr("sys.argv", ["record", "--out", str(tmp_path / "frames")])
    recorder.main()
    assert unrelated_survived == [True]
    assert cleaned_up == [True]
    assert handlers == original_handlers
