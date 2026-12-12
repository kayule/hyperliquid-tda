# Provenance and reproduction limits

This note separates historical evidence from the current repository. It records
what the available files support. New model fits and regression checks are
reported separately in [VALIDATION.md](VALIDATION.md).

## Historical artifacts and current code

The posted v2 LaTeX sources and figures in `paper/` and `paper2/` are historical
artifacts. Corrections are recorded in [ERRATA.md](../ERRATA.md), not applied to
the posted sources. The anchored plans, anchors and timestamp proofs retain their
original content; upgrading a proof adds attestations without changing its target.

The source code is a curated export of the development project. It has since
been cleaned and documented, so it is not a byte-identical checkout of either
commit named in the anchors. Those commits' histories are not included. Saved
logs can contain older labels and output wording that differ from current scripts.
They are evidence of recorded output, not proof that the current code generated
every artifact. Machine-specific paths in the exported logs were normalized and
UTF-16 logs converted to UTF-8 as described in [README.md](README.md).

The files in `env/` describe environments used for repository validation. They
are not established as complete environment locks for every historical run.
The Windows and Linux lists differ, including their Matplotlib versions; matching
a current environment does not establish the rendering provenance of every figure.
Keep software versions, commands, seeds and input hashes with any new outputs.

## Prior exposure and the Paper 2 test window

The frozen plan's P0 smoke paragraph explicitly records a descriptive BTC check
on **2026-06-01**, with 153,356 snapshots and 626 tail onsets, and describes it as
having no model. Although the paragraph calls this a "single train day", under
the reported April 27 start, 14-day training window, no validation window,
5-day test window and 5-day step, that date lies in **fold 4's test interval
[2026-05-31, 2026-06-05)** (zero-based numbering, UTC).

Paper 1 also studied June 1–6, dates reused in Paper 2. Thus the later test window
was not wholly unseen: it includes prior descriptive exposure and data previously
used in another study. The frozen plan is preserved, and this note corrects the
"train day" characterization without rewriting the registration. The available
record does not establish outcome-driven tuning from that exposure, nor does it
justify asserting that all test data were untouched before registration.

## What the timestamp evidence establishes

A verified OpenTimestamps proof binds the anchor bytes to an attested Bitcoin
block. The Paper 2 anchor in turn names the plan hash. This establishes that the
committed content existed by that block; a filename date or OSF registration date
is separate evidence. It does not prove who authored the content, when data were
first inspected, that there were no earlier experiments, or which code was run.

Paper 1's underlying protocol documents are not included, so their contents cannot
be checked from their hashes alone. Paper 2's plan is included. OSF access is
separate from proof verification: the records describe embargoes, but a sign-in
redirect alone cannot establish the reason for restricted access or an end date.
Verification steps and attested block information are in [README.md](README.md).

## Data coverage and missing evidence

The raw-file manifest identifies the historical capture but does not distribute it
or provide a download. Recording the feed now produces new data, not the historical
capture. The included Paper 1 cache enables selected analyses; it does not replace
the full archive for every result. Paper 2 matrix exports are not included, and the
export script does not retain the zigzag block.

Several original Paper 2 logs are absent, including those for Tables 4 and 5.
The [result map and recipes](README.md#where-each-result-comes-from) identify the
available scripts and evidence. A recipe is not a verified reproduction: compare
new outputs to the published values before making that claim, and keep new logs
distinct from historical ones.

The retained evaluation ends on June 12. Historical notes describe a lower capture
cadence afterwards, variously attributing it to the recorder or exchange. No
causal diagnosis is established here. Describe the observation as degraded
recorded coverage rather than asserting an exchange or recorder failure.
