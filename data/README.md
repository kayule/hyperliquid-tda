# Data

## Raw archive (not included)

Both papers use Hyperliquid's public WebSocket feed, recorded continuously for
five perpetuals (BTC, ETH, SOL, ORDI, TIA). The archive behind the papers covers
2026-04-27 to 2026-06-21 and is about 7 GB compressed, so it is not
redistributed. `raw_manifest.sha256` lists the exact day files the analysis
read, with their SHA-256 hashes. The manifest is an integrity reference, not a
download source. This repository provides no public download for the exact
historical capture; full reproduction is conditional on obtaining it separately.
A different archive of the same exchange is not assumed to be byte-equivalent.

Place the obtained files in a directory, set `AEGIS_ROOT` to that directory, and
check them against the manifest before a raw-data run. For example, in Bash,
with `AEGIS_ROOT` already set to an absolute path:

```bash
manifest="$PWD/data/raw_manifest.sha256"
(cd "$AEGIS_ROOT" && sha256sum --check "$manifest")
```

This checks bytes against the recorded hashes; it does not establish capture
completeness or recover missing frames. See [provenance](../docs/PROVENANCE.md).

The analysis windows inside that archive:

| Use | Days |
|---|---|
| Paper 1, registered train/test window | 2026-06-01 to 2026-06-06 |
| Paper 1, seven-fold extension | 2026-05-02 to 2026-06-12 |
| Paper 1, construction checks | short windows inside the period above (dates are in the output file names in `docs/`) |
| Paper 2, registered evaluation | 2026-04-27 to 2026-06-12 (47 days) |
| Paper 2, planned 56-day extension (not used: data recorded after 2026-06-12 is degraded, see the paper's protocol deviations) | 2026-04-27 to 2026-06-21 |

### Recording your own copy

`collector/record_hyperliquid.py` is the current descendant of the recorder used
for the archive, including changes made after the study window. It
subscribes to the `l2Book` and `trades` channels (and, since 2026-06-25, `bbo`)
for the given coins and appends every frame to one NDJSON file:

```
pip install -e ".[collector]"
mkdir -p data/aegis
python collector/record_hyperliquid.py --coins BTC,ETH,SOL,ORDI,TIA \
    --out data/aegis/hl_$(date -u +%Y%m%d).jsonl --duration_minutes 60
```

The recorder exits after `--duration_minutes`; run it in a loop that always
appends to the current UTC day's file, and gzip each finished day. The loader
reads files named `hl_YYYYMMDD.jsonl.gz` from the directory in the
`AEGIS_ROOT` environment variable (default `data/aegis/`).

A copy recorded now covers new dates, so results from it are a replication on
new data, not a reproduction of the published numbers. The feed itself may also
behave differently. The historical documentation reports roughly 0.54 s between
`l2Book` snapshots during the retained study window and a lower capture cadence
after June 12. The archive alone does not identify whether the change originated
at the exchange, in transport, or in the recorder. References to exchange
throttling or recorder degradation should not be read as an established cause.

### Frame format

One JSON frame per line, as received. The shapes below are schematic key/type
descriptions, not literal JSON examples:

- `l2Book`: full depth snapshot, 20 levels per side.
  `{"channel":"l2Book","data":{"coin","time","levels":[bids, asks]}}`, each
  level `{"px":str,"sz":str,"n":int}`; bids descending, asks ascending.
- `trades`: the fills since the previous frame.
  `{"channel":"trades","data":[{"coin","side","px","sz","time",...}]}`;
  `side` is the aggressor (`"B"` = taker buy, `"A"` = taker sell).
- `bbo` (only in files from 2026-06-25 on): best bid and offer, sent on change.

`time` is Unix milliseconds. `src/tda_reversals/data/aegis_loader.py` converts
every timestamp to microseconds and maps `side` to `"buy"` / `"sell"`.

Two quirks of the original archive are handled by the loader: files ending in
`.partial.gz` are fragments from a rotation bug and are skipped, and
2026-05-04 was split into `hl_20260504.jsonl.gz` plus
`hl_20260504.late.jsonl.gz`, which callers read together.

## Included derived data

`interim/rq1_hl/{COIN}_{YYYYMMDD}.parquet` (30 files, 26 MB) is the Paper 1
day-cache for the registered window 2026-06-01 to 06-06, written by
`scripts/rq1_hl.py`. Each row is one simulated maker order: its submission state,
fill outcome, the event-time reversal label, about 70 baseline microstructure
features and the 7 persistence-diagram features. Tables 3, 4 and 7, Figure 6
and the power and robustness checks of Paper 1 can be recomputed from these
files without the raw archive (see the main README).

Paper 2 feature-matrix exports are not included in this snapshot. The export
script needs the historical archive and omits zigzag features; see
[the reproduction map](../docs/README.md#paper-2). Missing original outputs and
raw-data access prevent treating this repository alone as a complete,
independently verified reproduction of every published table.

The current recorder reconnects with capped exponential backoff and restores its
subscriptions. A duration limit includes connection and retry waits; disconnect
losses cannot be recovered. The recorder does not rotate files automatically.
Derived-data licensing is described in [LICENSES.md](../LICENSES.md).
