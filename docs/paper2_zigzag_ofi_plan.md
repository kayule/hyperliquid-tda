# Paper 2 — Dynamic flow topology as a tail-move precursor

**Working title:** *Dynamic flow topology as a tail-move precursor: a registered
evaluation of zigzag persistence of order-flow imbalance on Hyperliquid
perpetuals.*

**Status:** design note + pre-registration draft. **Nothing in Sections
"Target", "Features", "Protocol", "Baselines", "Metrics" may be revised after the
first look at the test fold.** This note is the freeze artifact; a SHA-anchored
copy goes to OSF before any test-fold evaluation, exactly as for Paper 1
(see [[osf-registration-frozen]] for the discipline; this is a *new, separate*
registration, not an edit of the frozen Paper 1 one).

**Relationship to Paper 1.** Paper 1 (Karpov 2026a, SSRN, registered null)
showed that *static, per-frame* Vietoris–Rips persistence of three standard
order-book and trade-flow constructions is redundant with a ~70-feature
microstructure baseline for directional maker-order reversals. Paper 2 asks the
question that null *raises*: snapshot topology was uninformative — does the
**temporal** topology of order flow, tracked as genuine cross-time features via
zigzag persistence rather than differenced across an unsolved frame-matching
problem, carry **precursor** information for **tail** mid-moves, the regime where
critical-transition theory predicts a topological signature? Paper 2 reuses
Paper 1's data (aegis Hyperliquid archive) and rigor stack verbatim.

---

## 1. Thesis and mechanism

A liquidation/tail move is a self-exciting loop: price moves → positions cross
maintenance margin → forced market orders eat resting depth → price moves further
→ the next trigger cluster fires. Whether it runs away or self-quenches is a
branching-ratio question. We cannot reconstruct the trigger map L(p) or the depth
map D(p) from the public feed (no OI / clearinghouse state — see §7), so we do not
attempt a forward structural simulation. Instead we read the **temporal coherence
of order flow** topologically: order-flow imbalance (OFI) is a clean, fully
computable proxy for the pressure side of the loop, and its dynamic topology
should change *before* the tail move as flow becomes bursty and self-exciting.

**Why zigzag, not per-frame PD + finite difference.** Differencing a persistence
diagram across frames silently assumes the feature in frame *t* is the same
feature as in frame *t+1* — an unsolved matching problem. Zigzag persistence
(Carlsson–de Silva) builds X₀ ↪ X₀∪X₁ ↩ X₁ ↪ X₁∪X₂ ↩ … and returns genuine
cross-time bars: "this flow feature existed coherently from t=a to t=b, then died
Δ before the event." That is a far stronger and lower-noise statement than a
persistence velocity, and it is the rigorous version of the precursor mechanism.

**Critical-transition reading.** An approaching tipping point shows up two ways in
zigzag terms: (i) **death of a long-lived structural bar** (the stable flow
configuration breaking), and (ii) **rising turnover of short-lived bars**
(flickering — the system rapidly sampling basins). See §3 for which of these the
data cadence actually permits.

---

## 2. P0 audit result (DONE — frozen facts about the data)

Measured directly on `C:\Users\yury_\aegis_data\hl_20260427.jsonl.gz`
(266k l2Book + 76k trades events sampled):

- **Channels present:** `l2Book` (20 bid + 20 ask levels, keys `px, sz, n`),
  `trades`. **`n` = order count per level** — a free coarse queue-composition
  proxy (many-small vs few-large) without L4.
- **Cadence:** l2Book is a **throttled snapshot at ~538 ms median** (identical
  across all 5 symbols → a polling clock, not event-driven), p99 = 606 ms,
  p99.9 = 643 ms, rare ~6.5 s rotation hiccups.
- **NOT in the archive:** per-order IDs, addresses, explicit cancellations,
  liquidation flags, OI / clearinghouse state, funding. → No order-lifecycle, no
  liquidation labels, no L(p) reconstruction. This rules out the
  cancellation-optimality and forward-cascade-simulation paper families on this
  data and **forces the label-free target in §4.**
- **OFI is computable** exactly from consecutive 20-level snapshots
  (Cont–Kukanov–Stoikov and multi-level extensions).

**Consequence:** the only data-feasible zigzag substrate is **zigzag over an OFI
delay-embedding** (L2 + trades only). Zigzag over book voids needs finer/L4;
zigzag over the liq-map needs OI. Both are out of scope for Paper 2 and named as
future work tied to the specific missing data.

---

## 3. The 538 ms throttle splits the two EWS signatures (pre-committed framing)

This is a headline honesty point, not a caveat to bury:

- **Death of a long-lived structural bar** → **resolvable.** Such bars live
  seconds-to-minutes; 0.5 s cadence samples them 4–120×. This is the clean signal
  Paper 2 is powered to detect.
- **Sub-second flickering** → **capped.** A flow feature that is born and dies
  inside ~538 ms is invisible; only flicker slower than ~1.5 s (≥3 frames) is
  resolved. The fast-flicker EWS that critical-transition theory leans on hardest
  near the tipping point is exactly what the public-feed throttle eats.

Paper 2 therefore claims to test the **slow structural-bar-death** precursor and
is explicit that it is blind to sub-second flicker. We report this as a property
of the public feed, and quantify how much predictive power survives the
amputation. (L4/node collection would lift the cap — named future work.)

---

## 4. Target (label-free; FROZEN before any test-fold look)

No liquidation labels exist in the archive, so we do **not** label "cascades." We
label a fully-computable **tail mid-move onset**:

- Mid price m(t) from best bid/ask. H-horizon log return r_H(s) = log m(s+H) −
  log m(s), for **H ∈ {5 s, 30 s, 300 s}** (each a separate registered task).
- **Tail threshold θ_H** = the **q = 99th percentile of |r_H| on the TRAIN fold
  only**, frozen. (Symmetric: a tail is a large move in either direction — long
  squeezes and long liquidations both qualify.)
- A **tail onset** occurs at s if |r_H(s)| ≥ θ_H **and** |r_H(s′)| < θ_H for the
  immediately preceding non-overlapping window (so we label the *start*, not the
  middle, of a move).
- **Decision-time label** y(t) = 1 iff a tail onset occurs in the prediction
  window (t + δ, t + δ + H]. δ is the **embargo** (§6).

Class balance is low and clustered; this is intentional and dictates PR-AUC over
ROC-AUC (§8). The exact onset operationalization (overlap handling, how ties at θ
are broken) is frozen in P0 code (`paper2/tail_label.py`) before P1.

**P0 smoke (descriptive, single train day 2026-06-01 BTC, no model):** 153,356
snapshots / 23.0 h; multi-level OFI well-behaved (best-level mean +0.18, sd 14.2;
total sd 90.3). At H=30 s, q=0.99, 1 s grid: θ = 13.5 bps, 626 onsets, decision-
point positive rate **2.87 %** (higher than the per-point tail-event rate of ~1 %
because the W=30 s prediction window catches clustered onsets). This is the
expected rare-clustered-positive regime; it does not change the frozen design.

---

## 5. Features (FROZEN)

**Base signal.** Multi-level OFI vector per snapshot interval, computed
Cont–Kukanov–Stoikov-style on the 20-level book (per-level signed depth change at
fixed price, summed/weighted), plus trade-tape signed-notional flow aggregated to
the same 538 ms grid. Reuse Paper 1's `aegis_loader` for ingestion.

**Topological construction (the registered novelty).** Over a trailing window W:
1. Delay-embed the OFI signal (Takens) into ℝ^d. Embedding dimension d and lag τ
   are **hyperparameters frozen on the train fold** (chosen by false-nearest-
   neighbors / mutual-information, exactly the Paper 1 discipline of freezing
   tuning before test).
2. Build the **zigzag** filtration across the trailing window's frames
   (X₀ ↪ X₀∪X₁ ↩ X₁ …) and compute the zigzag barcode (H₀ and H₁).
3. **Barcode statistics over W** become the feature vector: bar count, mean and
   median bar length, birth–death rate (turnover), persistence entropy, longest-
   bar length, and the count of bars dying within the last frame (the
   structural-bar-death detector). These are the per-decision-time PD features.

**Tooling.** ripser for the go/no-go ordinary-PD probe (§9); Dionysus 2 for
zigzag; Dey–Hou near-linear graph-zigzag if a graph model is needed for HFT-rate
tractability. All persistence drops the infinite H₀ bar, consistent with Paper 1.

---

## 6. Leakage protocol (FROZEN) — inherited from Paper 1

- **Embargo gap δ** between feature window end and prediction window start, ≥ H so
  features cannot see the move that defines the label. Default δ = H. Enforced in
  code (`make_tail_labels` rejects δ < H and any horizon not a whole multiple of
  the grid step, so step truncation cannot shave the gap).
- **Purged walk-forward CV** over the 47-day archive: rolling train → embargo →
  test, with purging of overlapping-window samples at fold boundaries (Lopez de
  Prado). No single time index contributes to both train and test of a fold. The
  purge accounts for the label's *full* forward reach, **δ + W + H** — not δ + W:
  onset detection at the far end of the prediction window itself reads H further
  (`tail_label.label_lookahead_us`).
- **All thresholds and hyperparameters** (θ_H, d, τ, W, baseline regularization)
  frozen on the train fold and applied unchanged to test.

---

## 7. Data feasibility map (honest, pre-committed)

| component | needs | in aegis? |
|---|---|---|
| OFI + trade flow | L2 + trades | ✅ |
| tail-move label | mid only | ✅ (label-free, §4) |
| zigzag over OFI embedding | L2 + trades | ✅ |
| zigzag over book voids | finer/L4 | ⚠️ coarse only (>1.5 s) |
| zigzag over liq-map L(p) | OI / clearinghouse | ❌ future work |
| liquidation-specific labels | userEvents / OI | ❌ future work |

---

## 8. Baselines and metrics (FROZEN)

**Baselines TDA must beat or augment** (else "TDA rides as a passenger"):
1. Hawkes-intensity extrapolation on the trade tape (self-exciting baseline).
2. GBT on plain microstructure features: OFI levels, book slope, spread,
   imbalance, realized vol, trade burstiness, the `n` order-count proxy.
   (Implemented with sklearn `HistGradientBoostingClassifier` — LightGBM is not
   installed; HGB is histogram-based and handles NaNs natively. Early stopping is
   **off** with a fixed `max_iter`: sklearn's internal early-stop holdout is a
   *shuffled* split, which would leak serial correlation for clustered events and
   violate the walk-forward no-shuffle ethos.)
3. The static per-frame PD features from Paper 1 (does *dynamic* topology beat
   *static* topology — the direct Paper 1 → Paper 2 contrast).

**Incremental test:** does adding zigzag-barcode statistics to baseline (2) lift
held-out **PR-AUC**, with paired test + SHAP attribution? This is the registered
primary analysis, mirroring Paper 1's DeLong-on-AUC design but on PR-AUC because
events are rare and clustered.

**Metrics:** PR-AUC (primary), precision@k, **lead-time distribution** (an alarm
200 ms before is useless; 5–30 s is actionable), Brier score, calibration curve.
Plus an economic backtest: does acting on the signal beat no-action net of
false-alarm cost.

**Negative control (FROZEN):** time-shuffle the feature↔label alignment; the
signal must vanish. Reported as a registered falsification check, like Paper 1's
coordinate-shuffle null.

---

## 9. Go/no-go probe (BEFORE freezing → run on train-equivalent data only)

Cheapest test of whether there is a paper at all, analogous to Paper 1's
shuffle-probe gate:

> Build the OFI delay-embedding point cloud in pre-tail-onset windows vs random
> control windows; compute **ordinary** H₁ persistence (ripser, cheap) and compare
> barcode statistics. If per-frame PD already separates pre-tail from control,
> zigzag is worth the Dionysus investment. If it shows nothing, zigzag is unlikely
> to rescue it → pivot to the information-theoretic-ceiling companion (Path A).

~3 days, no Dionysus, no new data. **Run on the train portion only** so the
test fold stays clean for the registered evaluation.

---

## 10. Lit positioning (cite-and-distinguish in the intro, not in review)

- **Dynamic-network zigzag** (Dey–Hou graph-zigzag) — nearest methodological
  neighbor; we apply zigzag to an OFI delay-embedding, not an evolving graph.
- **Crypto-graph persistence-anomaly / persistence-velocity** line — closest in
  spirit; we replace velocity (frame-differenced) with true zigzag bars.
- **Econophysics OFI → impact** (Cont–Kukanov–Stoikov; Bouchaud) — the base
  signal; our contribution is its dynamic topology, not the OFI itself.
- **TDA-crash-warning** literature (Gidea–Katz; Ismail et al.) — we explicitly
  avoid its chronic flaw (in-sample retrodiction of a known crash) via embargoed,
  purged, out-of-sample design with a falsification control.
- **Belief on novelty:** zigzag-on-LOB / zigzag-on-OFI appears not to exist;
  confirm with a focused search before claiming it.

---

## 11. Phases

- **P0 (DONE):** aegis audit (§2) + freeze label/feature/protocol code.
- **P1:** baselines — Hawkes extrapolation, microstructure GBT, Paper-1 static-PD
  carry-over. This is the bar to beat.
- **P2:** zigzag-of-OFI features (Dionysus); the registered incremental PR-AUC test.
- **P3:** ablation + SHAP + calibration + lead-time distribution + economic backtest.
- **P4:** robustness (regimes, per-symbol, embargo sensitivity) + the negative
  control + an L4/node-collection note as the named extension.

---

## 12. Open questions / risks

- **Might also be null.** Acceptable: the rigor stack makes a null publishable,
  and two registered honest results on one venue is a coherent research identity,
  not a failure. Paper 2 has a better prior than Paper 1 (dynamic > static;
  tail-target > directional-reversal for topological precursors) but is not a
  guaranteed positive.
- **Zigzag compute at HFT rate.** Mitigate with graph-zigzag (Dey–Hou) and/or
  coarsening the window; profile in P2 before committing to full-archive runs.
- **Embedding-parameter sensitivity.** Frozen on train; report sensitivity in P4.
- **Rare-event power.** ~1% positive class; pre-compute MDE for PR-AUC lift, mirror
  Paper 1's power analysis so the null (if it comes) is informative.

---

## 13. Future work (one pursued, rest tied to a specific gap — do not catalogue)

- **Pursued sequel:** zigzag-of-OFI (this paper).
- **Book-void zigzag** ↔ fixes the 538 ms throttle; needs L4/node collection.
- **Liq-map stress-filtration merge-tree** ("корона") ↔ the fuel–conduit geometry;
  needs OI/clearinghouse snapshots — add to aegis collector now so the backfill
  exists later.
- **Ball Mapper (Dłotko)** ↔ no global picture of where tail states live in
  state space; exploratory/interpretability only, wrapped in bootstrap stability.
- **Multiparameter persistence (RIVET)** ↔ fuel and conduit currently computed
  separately then glued; speculative, no complete discrete invariant.
