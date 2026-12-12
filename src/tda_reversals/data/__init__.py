"""Loading of the recorded Hyperliquid archive.

Conventions used throughout the package:

- timestamps are int64 microseconds since the Unix epoch, UTC (the archive
  records milliseconds; `aegis_loader` converts on load);
- trade ``side`` is the taker side, ``"buy"`` or ``"sell"``;
- tickers have the form ``hl:<coin>``, e.g. ``hl:btc``.
"""
