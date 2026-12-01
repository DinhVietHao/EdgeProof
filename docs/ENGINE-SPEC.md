# ENGINE-SPEC — single home for engine/domain rules (D-006)

## §1 Invariants (MUST hold; each needs a test)
1. No look-ahead: a decision at bar i uses data ≤ bar i close. HTF values come from the last CLOSED HTF bar.
2. Orders created at bar i act from bar i+1. Limit fills only on later bars; expire after max pending.
3. Intrabar ambiguity: if SL and TP are both reachable in one bar, SL first.
4. Costs always on: spread (per-session/news widening model), slippage, commission, swap per night held. A "no-cost" run must be explicitly flagged in its output.
5. Gaps: if bar opens beyond SL, fill at open, not at SL.
6. One trade = one result row (partial closes aggregated); win/loss decided at full close.
7. Parameters are explicit inputs (frozen dataclass/Pydantic). No module-level mutable config.
8. Deterministic: same data hash + params + seed → identical output. Reports record data hash, params, seed, engine version.
9. Strategy evaluation is reported in R-multiples with fixed risk; compounding balance curves are secondary.
10. Every evaluation includes: random-entry baseline (same count, same exits, ≥ 20 seeds), cost stress (×2 cost), trade count, OOS-only walk-forward figures when parameters were fitted.
11. Walk-forward: fit on window k, test on window k+1, roll. Never report fitted-period results as validation.

## §2 Golden / parity tests
- Golden test = fixed dataset + params → stored expected metrics. Any engine change reruns it. Changing expected values requires a D-id.
- First golden = parity with the trading-copilot reference strategy (§3 Reference strategy), matching the values in §4 Parity reference values (D-009).

## §3 Reference strategy (port of trading-copilot, H1 XAUUSD)
- Signal: SMA10 crosses SMA21 on close (bull: prev fast ≤ prev slow and fast > slow; bear mirrored).
- VSA (rolling 20 bars, excluding current): volume climax >2.0×avg, high >1.3×, low <0.7×; spread wide >1.5×, narrow <0.7×; close position ≥0.66 near-high, ≤0.33 near-low; trend = close[i-1] vs close[i-6], ±0.1% threshold.
  Bull-supportive: no_supply (bear bar, low vol, narrow, downtrend), selling_climax (climax, wide, downtrend, close near-high), stopping_volume (downtrend, high/climax vol, close not near-low). Bear-supportive: no_demand (bull bar, low vol, narrow, uptrend), buying_climax (climax, wide, uptrend, close near-low).
- Trade only if a supportive VSA bar exists in bars [i-8, i] and ATR14(Wilder) > 0.
- Geometry (advanced): entry = close; if |close − SMA10| > 1.6×ATR → limit at bar midpoint. SL 2.5×ATR, TP1 2.5×ATR (close half), TP2 5.5×ATR. Breakeven when close moves ≥ 1.2×current ATR in favor.
- Risk 2% of balance if with SMA200 trend, else 1%; min lot 0.01; contract 100; cost (0.30 spread + 0.15 slippage) × 100 × lot per exit. Max hold 120 bars, max pending 12 bars.
- Per-bar order: pending fills → active (SL check, breakeven, TP1, TP2, max hold) → new signal.
- HTF filter variant: keep signal only if H4 and D1 SMA10/21 bias (from previous closed group of 4 / 24 H1 bars) both match direction.
- Slicing: 125,206 H1 bars split into 10 slices of N//10 (last takes remainder); indicators recomputed per slice; simulation starts at bar 200.

## §4 Parity reference values (from trading-copilot code, run 2026-11-30)
The trading-copilot source commit and data file sha256 must be recorded in this section before claiming parity against these values. The source commit, data file names and data file sha256 are unknown — Hào.
Raw, per slice — PF: 0.90 1.11 1.36 0.97 1.00 1.06 0.99 0.82 1.01 1.69 | trades: 219 264 222 200 197 203 164 224 198 143 | mean PF 1.09 | worst maxDD 42.5%.
HTF-filtered — PF: 1.43 1.37 1.09 1.26 1.64 1.25 1.32 1.09 0.72 2.21 | trades: 61 61 77 51 41 50 45 60 50 47 | mean PF 1.34 | worst maxDD 21.3%.
Parity tolerance: PF ±0.01, trades exact. Parity mode reproduces trading-copilot quirks (no gap fill, no swap, fixed cost). Production mode must follow §1 items 4–5. Add a production-mode golden only after the parity golden passes.
