# ENGINE-SPEC — single home for engine/domain rules (D-006)

## §1 Invariants (MUST hold; each needs a test)
1. No look-ahead: a decision at bar i uses data ≤ bar i close. HTF values come from the last CLOSED HTF bar.
2. Orders created at bar i act from bar i+1. Limit fills only on later bars; expire after max pending.
3. Intrabar ambiguity: if SL and TP are both reachable in one bar, SL first.
4. Costs always on: spread (per-session/news widening model), slippage, commission, swap per night held. A "no-cost" run must be explicitly flagged in its output.
5. Gaps: if a bar opens beyond SL, fill at the open. Apply the [R12 limit fill-row exception](#r12-card-entries-d-117-d-120) when the position opens on that row.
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
  Bull-supportive: no_supply (not a bull bar: close ≤ open, so a doji qualifies; low vol, narrow, downtrend), selling_climax (climax, wide, downtrend, close near-high), stopping_volume (downtrend, high/climax vol, close not near-low). Bear-supportive: no_demand (bull bar: close > open; low vol, narrow, uptrend), buying_climax (climax, wide, uptrend, close near-low).
- Trade only if a supportive VSA bar exists in bars [i-8, i] and ATR14(Wilder) > 0.
- Geometry (advanced): entry = close; if |close − SMA10| > 1.6×ATR → limit at bar midpoint. SL 2.5×ATR, TP1 2.5×ATR (close half), TP2 5.5×ATR. Breakeven when close moves ≥ 1.2×current ATR in favor.
- Risk 2% of balance if with SMA200 trend, else 1%; min lot 0.01; contract 100; cost (0.30 spread + 0.15 slippage) × 100 × lot per exit. Max hold 120 bars, max pending 12 bars.
- Per-bar order: pending fills → active (SL check, breakeven, TP1, TP2, max hold) → new signal.
- HTF filter variant: keep signal only if H4 and D1 SMA10/21 bias (from previous closed group of 4 / 24 H1 bars) both match direction.
- Slicing: 125,206 H1 bars split into 10 slices of N//10 (last takes remainder); signal indicators recomputed per slice (HTF bias groups use the full dataset, see Parity quirks); simulation starts at bar 200.
  A slice shorter than 250 rows is an error (trading-copilot skipped such windows; the parity dataset has none; D-072).
- Parity parameters (parity mode; trading-copilot ee60ee3; D-061):
  - P1 Starting balance: 1,000 account units per pass.
  - P2 Lot = balance × risk% / (|entry − SL| × 100), with the balance at market creation or limit fill; floor 0.01; no lot step, rounding or maximum. TP1 closes exactly half the current lot, which may be below 0.01.
  - P3 SL/TP distances use Wilder ATR14 at the signal (crossover) bar (first TR = high − low; seed = mean of the first 14 TRs); they are fixed at signal time and kept unchanged when a limit fills.
  - P4 Stretched entry when |close − SMA10| > 1.6×ATR (strict): limit price = low + 0.5 × (high − low) of the signal bar (this arithmetic order), no offset. It can fill at that price on bars i+1 … i+12 inclusive (buy: low ≤ price; sell: high ≥ price); untouched after bar i+12, it expires.
  - P5 Per bar for an open position: existing SL first (touch closes the whole remaining lot at the SL price); then breakeven (close moved ≥ 1.2×current ATR in favor → SL = entry, first tested on the next bar); then TP1 half-close; then TP2 closes the remainder. TP1 and TP2 may both fill on the bar that set breakeven.
  - P6 Each slice, and each raw or filtered pass, starts independently: balance 1,000, peak reset, no pending or open orders; P&L compounds within the pass; at slice end, pending orders and any remaining open lot are discarded without liquidation and enter neither the trade count nor PF; P&L already realized by TP1 on such a position stays in balance and drawdown.
- Parity quirks (parity mode only; production follows §1):
  - Market entries fill at the signal bar's close (bar i) and are first managed on bar i+1.
  - A breakeven stop set on a bar is not checked on that bar.
  - Stops fill at the stored level even when a bar opens beyond it; fixed cost (0.30 + 0.15) × 100 × lot on every exit, including partial and breakeven exits; no swap; no commission.
  - Limit fills are managed on their fill bar (holding age 1); market positions reach age 1 on the next bar; at age 120 the remainder closes at the bar close.
  - No cap on concurrent pending or open orders; pending fills are sized before same-bar exits update the balance; market entries are sized after them.
  - SMA200 master trend is bull only if close > SMA200 (strict); equality, and an unavailable SMA200 (the close is used in its place), count as bear. So at equality a short is with the trend (2%) and a long is against it (1%).
  - HTF groups of 4 / 24 H1 rows are anchored at the first CSV row of the full dataset and continue across slices; an unavailable SMA gives no bias; fast = slow counts as bear.
  - Timestamps stay CSV strings (dots → hyphens), no timezone; HTF bias joins by exact string.
  - A pass stops at the next loop check once balance ≤ 0.
  - Metrics: a trade is a fully closed position; PF = sum of closed-trade net P&L > 0.01 divided by |sum of net P&L < −0.01| (values in [−0.01, 0.01] are excluded from both sums but still counted as trades); if the loss sum is 0, PF = ∞ when the profit sum > 0, else 0; maxDD uses realized balance after each bar; mean PF averages unrounded slice PFs with infinite PF counted as 0; worst maxDD = largest slice maxDD.

## §4 Parity reference values (from trading-copilot code, run 2026-11-30)
Source: trading-copilot commit ee60ee3b8fe7d242bba1b906313cc0a9328d08a0, script apps/backend/src/modules/pattern-detector/backtest/pattern-geometry-htf-filter.backtest.ts, run from apps/backend with the lockfile's tsx 4.22.5 on Node v24.22.3; data apps/backend/data/XAU_1h_data.csv (125,206 rows), sha256 32134013556e938925f0cc696794838178d1feb00ead86d26f7e1313e7da121f. Reproduced 2026-12-01: two byte-identical runs; every value below matches (D-061).
Raw, per slice — PF: 0.90 1.11 1.36 0.97 1.00 1.06 0.99 0.82 1.01 1.69 | trades: 219 264 222 200 197 203 164 224 198 143 | mean PF 1.09 | worst maxDD 42.5%.
HTF-filtered — PF: 1.43 1.37 1.09 1.26 1.64 1.25 1.32 1.09 0.72 2.21 | trades: 61 61 77 51 41 50 45 60 50 47 | mean PF 1.34 | worst maxDD 21.3%.
Parity tolerance: PF and mean PF ±0.01, trades exact, worst maxDD ±0.05 percentage points (D-072). Parity mode reproduces trading-copilot quirks (no gap fill, no swap, fixed cost). Production mode must follow §1 items 4–5. Add a production-mode golden only after the parity golden passes.

## §5 Data and indicators
- Candles: ts as minute-resolution datetime without timezone; open, high, low, close, volume as float64; metadata volume_kind (tick | real | unknown), timezone (caller-supplied name, or unknown) and source sha256. Every Candles instance holds equal-length, read-only arrays (D-064).
- Loader (fail closed): header `Date;Open;High;Low;Close;Volume`, Date `YYYY.MM.DD HH:MM`, finite numbers, strictly increasing timestamps, high ≥ max(open, close), low ≤ min(open, close), volume ≥ 0. Registered datasets also match sha256 and row count. Missing bars are not filled.
- Registered datasets are read from the directory passed by the caller, by default `EDGEPROOF_DATA_DIR`, and never committed.
- Parity dataset `XAU_1h_data.csv`: Kaggle “XAU/USD Gold Price Historical Data (2004-2026)”, an MT4 server export with bar-open labels, tick volume and no spread column. The uploader lists the dataset as CC0. `volume_kind` is `tick` and `timezone` is `None` because the server clock does not follow a single IANA zone. See §10 Clock map and D1/W1/H4 bars (D-111).
- Registered dataset `XAU_1m_data.csv`: 6,789,606 M1 rows from the same MT4 export. `volume_kind` is `tick` and `timezone` is `None` because the server clock does not follow a single IANA zone. M1 aggregation to the hour reproduces the H1 labels and OHLCV (D-111, D-115).
- Indicators (production): SMA; WMA with weights 1…n oldest to newest; EMA seeded with the SMA of the first n values, α = 2/(n+1); RSI with Wilder smoothing seeded with the mean of the first n changes (avg loss 0 → 100; no gain and no loss → 50); ATR with Wilder smoothing, TR[0] = high − low, seeded with the mean of TR[1..n], first value at index n. SMA sums each window oldest to newest, one addition at a time (left fold), not pairwise or compensated (D-068). Warm-up values are NaN. SMA, WMA, EMA and RSI allow leading NaN input and reject NaN after the first valid value; true range and ATR reject any NaN. ATR needs more than n bars; with n or fewer, both seeds return all NaN. Wilder seeds (RSI, ATR) are summed left to right.
- Parity ATR: seed = mean of TR[0..n−1], first value at index n−1 when there are more than n bars (§3 Reference strategy, P3). Indicator parity check against trading-copilot formulas: max abs diff ≤ 1e-9 and identical decision signs.

### R12 card inputs

- R12 volume inputs are one-dimensional. Nonnegative Python and NumPy
  integers keep their exact counts. Floating-point counts must be finite,
  nonnegative, integral and at most `2**53` (inclusive). Invalid counts,
  including booleans, raise `ValueError` with the zero-based row (D-117, D-123).
- Use the 20 observed rows ending at the stated bar, including that bar, for
  the float64 tick-volume MA20. Include every volume in MA20. MA20 is
  unavailable until the twentieth row. Count only observed rows for all bar
  lookbacks. Label volume results “tick volume, single MT4 feed, broker
  unknown” (D-117).
- Each bar's spike status uses its own 20-row window, including that bar.
  Compare the integer tick counts exactly. A bar is a spike if `20 × volume`
  is strictly greater than `3 × sum of the 20 volumes`. Equality is a
  non-spike. The first 19 rows have unknown spike status (D-123).
- A spike-excluded volume mean uses the non-spike rows of the requested
  inclusive row range. Sum the retained counts as exact integers and divide
  by the number of retained rows to return a correctly rounded float
  (D-117, D-123). It is unavailable (`None`) if the range is empty,
  extends outside the observed rows, contains an unknown spike status or has
  no non-spike rows. A required unavailable mean yields no setup or no vote,
  according to the card rule. `PreparedVolumeSeries` stores validated tick
  counts and spike statuses once for repeated mean queries.
- Use production Wilder ATR(14) at the stated bar, first available at
  zero-based row 14. An out-of-range or non-finite ATR is unavailable. Where
  the rule needs positive ATR, zero and negative values are also unavailable.
  A required ATR, MA20 or lookback with insufficient history gives no setup.
- For H-055L, the 250 D1 rows end at the last D1 scheduled close at or before
  the H1 box-confirmation close. The ending D1 row is included, including
  when the two closes coincide. See [§10 Clock map and D1/W1/H4 bars](#10-clock-map-and-d1w1h4-bars).

## §6 Simulator

`engine.sim.run(candles, intents, atr, config)` accepts market and limit
`OrderIntent`, `StopIntent`, and R12 `CardIntent` values sorted by candle index,
retaining input order within a bar. It ignores and counts intents before
`start_bar` and rejects out-of-range indices. Entry sides use `Direction`.
`OrderIntent` kinds use `EntryKind` and `CardIntent` kinds use `CardEntryKind`.
Combining `CardIntent` with either legacy intent type raises `ValueError`,
including when the precomputed input contains an ignored intent.
`SimConfig` contains `CostModel` and `LotRules`. ATR
and per-bar spread, swap and rollover arrays match candle length. `BoolArray`
is the rollover mask type.

| Field | `SimConfig.parity()` | Production |
| --- | --- | --- |
| `start_balance` | 1000 | Explicit positive account balance |
| `sizing_balance` | `None` | `None` uses realized balance at each fill. A finite positive value supplies a fixed sizing balance in account units. |
| `stop_on_ruin` | `True` | Stop before a bar when realized balance is nonpositive. `False` allows processing through the last bar. |
| `digits` | `None` | Nonnegative price decimal places. Required for runs that contain or produce a `CardIntent`. |
| `contract_size` | 100 | Explicit positive units per lot |
| `start_bar` | 200 | Explicit first simulated bar index |
| `max_hold_bars` | 120 | Explicit positive holding period or `None` for no holding cap |
| `max_pending_bars` | 12 | Explicit positive pending period |
| `breakeven_atr_multiple` | 1.2 | Explicit nonnegative threshold |
| `market_fill` | `signal_close` | `next_open` |
| `gap_fill` | `at_level` | `at_open` |
| `costs` | Spread 0.30, slippage 0.15, zero commission and swap, no rollover mask | Explicit spread (scalar or per bar), slippage, commission, signed swap rates (scalar or per bar for each side), and optional rollover mask |
| `lots` | Minimum 0.01, no step or cap, `allow` for partials | Explicit minimum, optional step and cap, and `allow` or `skip` for partials |
| `max_open` | `None` | Optional combined cap on legacy open positions and pending orders |
| `end_of_data` | `discard` | Explicit `discard` or `close_at_last_close` |

1. If `stop_on_ruin` is `True`, stop before processing a bar when balance is
   nonpositive.
2. Fill legacy pending orders in creation order. Markets fill at the next open and
   limits at their fixed price on a touch. The limit's final eligible bar is
   the signal bar plus `max_pending_bars`. Check the touch before expiring it.
   `StopIntent` and `CardIntent` follow their execution rules below.
   For every fill, including signal-close entries, reject the order before
   sizing if its price is at or below SL for a long or at or above SL for a
   short, or if per-lot risk (absolute fill-to-stop distance × contract size)
   fails the `> 0` check. Increment `rejected_at_fill` without opening a
   position, recording an exit, or changing balance. Size other fills as
   sizing basis × risk fraction / per-lot risk. Use `sizing_balance` when
   supplied and the current realized balance otherwise. With a configured step,
   compute
   `n = floor(Fraction(lot) / Fraction(str(step)) + Fraction(1, 10**9))`
   and use `float(n × Fraction(str(step)))`.
   Then cap at `max_lot` if configured and raise to `min_lot`. The cap also
   applies when a valid fill is close to SL.
   For a non-finite raw lot, skip the step floor and use the configured
   `max_lot` before applying `min_lot`, or raise `ValueError` if no cap exists.
3. Manage open positions in position creation order. Pending fills start at
   age one. Limit, SL, and TP touches include equality. Check the existing
   SL first. `at_level` exits at SL. With `at_open`, use the open if it
   is strictly below SL for a long or strictly above SL for a short, subject
   to the [R12 limit fill-row exception](#r12-card-entries-d-117-d-120).
   Otherwise use SL. For `OrderIntent` positions, then set breakeven if the
   favorable close move reaches the configured multiple of current ATR. NaN ATR
   prevents a breakeven adjustment. Test the adjusted stop from the next
   bar. At TP1 close exactly half under `allow`. Under `skip`, apply the same
   step floor to half if a step is configured and retain the whole lot if that
   half is below the minimum. Check TP2 next. `StopIntent` and `CardIntent`
   positions use a single full target after the SL check. All targets fill at
   their levels, including on a more favorable open. After the target checks,
   close at the executable bar close when holding age reaches a configured
   maximum. Increment the age of survivors.
   Apply rollover swap to positions that survive management.
4. Process new intents. Count legacy intents skipped by the open-plus-pending cap.
   Signal-close entries are sized at
   that close and first become eligible for management (at age one) and swap
   on the next bar. A next-open market intent on the last bar
   counts as expired.

`OrderIntent` exits, including partials, immediately update balance by gross P&L less
`(spread_at_exit + slippage) × contract_size × closed_lot +
commission_per_lot × closed_lot`. `StopIntent` and `CardIntent` incorporate spread in
execution prices, so their exits charge only `slippage × contract_size × closed_lot +
commission_per_lot × closed_lot`. Each marked rollover adds the signed per-lot
swap rate for the position's side × remaining lots to balance and the
position's P&L. Use the scalar rate or the array element at the rollover bar
index. Each per-bar rate array is one-dimensional, contains finite float64
values and has one value per candle. `cost_free` is true when all monetary cost
components are zero.

At the end, expire pending orders as described under Order events.
`discard` returns remaining positions as
`OpenPosition` snapshots and keeps realized P&L in balance.
`close_at_last_close` closes remaining lots at the last simulated executable close with
the usual exit cost, including after an early balance stop. `stopped_at_bar`
is the index of the first bar skipped due to nonpositive balance, or `None`
if no bar was skipped for that reason. `SimResult` holds the realized balance
after each simulated bar, with NaN for bars before the start or left unsimulated by
an early stop. It also holds final balance, counters, configuration, and one
`TradeRecord` per fully closed position. Each record aggregates its
`ExitFill` values and any swap. Exit reasons are `sl`, `breakeven_sl`, `tp`,
`tp1`, `tp2`, `max_hold`, and `end_of_data`. The R-multiple is net P&L divided by initial
price risk × contract size × initial lots.
`SimResult.equity` holds, at every bar where `balance` is written, that balance
plus the gross floating P&L of lots still open at the executable bar close
((close − entry) × side × contract size × remaining lots). Pending orders add
nothing, and positions dropped by `discard` stay in the last bar's equity.
Trade records and open positions carry MFE and MAE in price units (≥ 0). Each
managed bar before the final exit adds its full executable high and low. The
final exit bar adds only the exit price (D-074).

### Policy runs

`engine.sim.run_policy(candles, policy, atr, config)` takes a `Policy`
implementing `on_bar(bar, events) -> Sequence[Intent | CardOrderAction]`. At
each processed bar from `start_bar`, handle pending fills and ordinary
expiries, manage open positions, apply rollover swap, then call the policy
before processing close actions and new intents. Pass all events emitted since the
previous call in processing order. This includes the previous bar's submission
events, such as `placed` and `skipped_busy`, before the current bar's events.

Every returned intent or action must name the current bar. Invalid indices
raise `ValueError`, including a `StopIntent` on the final candle. A batch
that combines CardIntent and legacy intents or changes the established intent
family raises `ValueError`. Process the intents in returned order and assign
zero-based intent indices in submission order across the run. When the run stops,
terminal expiry and close-out events are
recorded in `SimResult.events`. The callback runs only on processed bars.
`ignored_intents` is always zero. For sorted precomputed intents with no
signal before `start_bar`, returning the same intents and close actions on
their respective bars produces the same `SimResult` as `run()`.

### Stop entries

`StopIntent` takes the direction, zero-based signal bar `s`, bid-side
`entry_level` and `stop_level`, positive `target_multiple` (`k`), and
`risk_fraction`. Levels and multiples must be finite. A long entry is above
its stop and a short entry is below its stop. The signal index must satisfy
`0 ≤ s < candle_count − 1`. Invalid inputs raise `ValueError`.

Candles are bid OHLC. At placement, use spread on bar `s` to set the long
ask trigger to `entry_level + spread_s` and the short ask SL to
`stop_level + spread_s`. The long SL and short trigger stay at their bid
levels. Compare ask levels with bid OHLC plus the spread of the bar being
tested. Compare bid levels directly with bid OHLC. Equality counts.

| Execution rule | Long | Short |
| --- | --- | --- |
| Entry at the open if through or at the trigger | Ask open ≥ trigger | Bid open ≤ trigger |
| Otherwise enter at trigger on touch | Ask high ≥ trigger | Bid low ≤ trigger |
| Protective SL touch | Bid low ≤ SL | Ask high ≥ SL |
| Full target touch | Bid high ≥ target | Ask low ≤ target |

Only bar `s + 1` is eligible. An untouched stop expires on that bar even
if `max_pending_bars` is larger. The bid-level ordering validated at intent
construction makes stop-intent `R` positive. `R = abs(fill − SL)` is the
initial risk per unit, including spread once. Use it for sizing and the
R-multiple denominator.
Reject a fill with nonpositive risk, or with a nonfinite per-lot risk or
target. The full target is `fill + k × R` in bid prices for a long and
`fill − k × R` in ask prices for a short.

Starting on the fill bar, test SL first and use `gap_fill` with the bid open
for a long or ask open for a short. Then test the target, exiting the full
position at the target price with reason `tp`. Breakeven is disabled for
stop-entry positions regardless of the ATR setting. The fill bar counts as
age one for `max_hold_bars`. Holding-period and end-of-data closes, equity,
and excursions use bid prices for longs and ask prices for shorts. The
configured end-of-data policy applies. Cost stress (§9 Cost stress) replays
the same stop intents and derives levels using the doubled spread input.

### R12 card entries (D-117, D-120)

`CardIntent` takes the zero-based submission bar `s`, direction, entry kind,
protective stop, and risk fraction. Supply an entry level for a limit or stop
and exactly one target specification, an absolute price or a positive initial
R multiple. Round each submitted order level once, at submission or replace,
to the grid one tick against the trader: buy entry levels up, sell entry
levels down; long SL down, short SL up; long absolute targets up, short
absolute targets down. A level already on a tick, `round(level, digits) == level`,
stays unchanged; another level within `eps` of a tick stays on that tick (D-128).
`round_order_level` implements this rule; card code uses it for
trade-like level races, and detection levels stay exact. Nonfinite levels are
not rounded. The price grid is
`point = 10 ** -digits`, with `digits` from `SimConfig`. The XAUUSD card
preset supplies `digits=2` (point `0.01`). Raise `ValueError` if a
`run()` input or `run_policy()` submission contains a `CardIntent` and
`digits` is missing. Legacy order and stop intents ignore `digits`.

For R12, normalize each bid OHLC quote with Python `round(bid, digits)`.
Derive each ask quote with `round(round(bid, digits) + spread, digits)`
using that row's spread. Use these quotes before comparing levels or doing
arithmetic for touches, fills, gaps, risk, exits, equity, and excursions.
Quote-to-level comparisons treat prices as equal within
`eps = 10 ** -(digits + 7)` (`1e-9` for XAUUSD), per D-117 and D-120.
For prices `a` and `b`, `a ≥ b` means `a − b ≥ −eps` and `a ≤ b` means
`a − b ≤ eps`. A strict comparison requires a difference beyond `eps`.
This rule applies to touches, opening gaps, and fill geometry. A one-point
miss stays a miss. Keep rounded levels at their stored values and use those
values for fills and exits specified at a level.

| Rule | Long | Short |
| --- | --- | --- |
| Limit entry | Ask low ≤ entry level | Bid high ≥ entry level |
| Stop entry | Ask high ≥ entry level | Bid low ≤ entry level |
| Market entry | Next row's ask open | Next row's bid open |
| Protective SL | Bid low ≤ SL | Ask high ≥ SL |
| Full TP | Bid high ≥ target | Ask low ≤ target |

On a limit touch, fill at the limit price, including on a favorable opening
gap. On a stop-entry touch, use the ask open if it is at or above the long
trigger, or the bid open if it is at or below the short trigger. Other stop
entries fill at the trigger. Market orders touch only on row `s + 1`,
regardless of `market_fill`. All three kinds expire on submission on the
final row if placed there, which has no eligible future row.

Initial price risk is `R = abs(fill − SL)` on the executable prices. Size
with this risk and use the realized lot for the initial money-risk denominator.
At fill, reject a long at or below SL or at or above an absolute target,
and reject a short at or above SL or at or below an absolute target.
This includes a gapped market or stop fill at the boundary. These
rejections have reason `gap_invalid`. Nonfinite
calculated risk or target geometry has reason `nonfinite_geometry`. After
sizing, also reject with `nonfinite_geometry` if
`abs(fill − SL) × contract_size × lot` is nonfinite. Keep an absolute
target at its rounded level. Resolve a submitted R multiple `k` once at
fill as `fill + k × R` in bid terms for a long or `fill − k × R` in ask
terms for a short, then round it like an absolute target.

Check SL before the full target on every managed row, including the fill
row. When a limit fills on a row that also touches SL, exit at the SL
level. The opening quote precedes the assumed limit fill. Use `gap_fill`
on the executable side from the next row for limit entries and from the
fill row for stop and market entries. Fill targets at their level even on
favorable gaps. Breakeven and partial exits are disabled. Exit quote,
equity and excursions use bid prices for longs and ask prices for shorts.
Configured time and end-of-data policies apply. The §12 Card runs preset
has no holding cap and discards open positions at the end.

Gross P&L is the side-signed difference between entry and exit quotes times
the filled units. Spread is embedded in those prices. At a full exit, book
slippage times the units and commission per lot times the lot size, then
include any signed swap in trade net P&L. There is no entry slippage charge.
Net R is the trade net P&L divided by initial money risk. Use the existing
§12 Card runs costs, rollover and sizing preset. Cost stress replays the
same submitted levels using the stressed costs.

#### R12 resting orders (D-117, D-120, D-124)

- A simulation run represents one hypothesis. An open position makes it
  busy. Resting orders use no slot in the legacy combined cap. At each close,
  place all same-side CardIntent submissions independently. If both sides
  are submitted at the close, emit `both_sides` for each new setup without
  placing an order. Previously resting orders remain live.
- Assign a zero-based setup ID in bar and input order to every processed
  submission, including a submission ending as `both_sides`. The ID survives
  replacement and appears on its events, closed trade, and open-position
  snapshot where applicable. `intent_index` still identifies the original
  submission.
- A resting limit or stop armed on row `s` is eligible on rows `s + 1` through
  `s + life`, inclusive. `CardIntent.pending_bars` is an optional positive
  integer life in observed rows. The default is `SimConfig.max_pending_bars`.
  Count rows across timestamp gaps. Check the touch on the last eligible row
  before logging `expired` for an untouched order. A market order always uses
  one row and supplying `pending_bars` for it raises `ValueError`.
- Freeze busy at the start of the row, before position management. Use the
  entry-kind touch rules above on all eligible orders. If busy, consume every
  touch as `skipped_busy`, even when a position exits on that row. If flat
  and both sides touch, consume all touches as `both_sides`.
- If flat and one side touches, calculate distance in float64. Let
  `bid_open_t = round(open_t, digits)` and
  `ask_open_t = round(bid_open_t + spread_t, digits)`. For a stored entry
  level `E`, use `d = abs(ask_open_t − E)` for buys and
  `d = abs(bid_open_t − E)` for sells. A market touch has `d = 0`.
  Find the smallest distance `d_min` among remaining touches. Among orders
  with `d <= d_min + eps`, choose the earliest arming row, then the lowest
  setup ID. Use `eps = 10 ** -(digits + 7)`. A rejected attempt consumes that
  order with its rejection reason. Recompute the choice from the remaining
  touches until one fills or none remain. Once one fills, consume all other
  touches as `skipped_busy`. Touches are consumed exactly once.
- `run(..., actions=...)` accepts close actions sorted by decision bar inside
  the simulation range. `run_policy` can return the same actions from
  `on_bar`. At a processed close, apply the actions in their supplied order
  before new submissions. Fills, ordinary expiries, position management and
  swap on that row have already occurred. Action effects on eligibility
  begin on the next observed row.
- `CancelOrder(bar, setup_id)` removes a resting order and emits `cancelled`.
  `ReplaceOrder(bar, setup_id, ...)` updates the entry, stop, target and life,
  and emits `replaced`. Validate the replacement as a new CardIntent.
  Preserve the setup ID, direction, entry kind, risk fraction and original
  submission row. The replace row becomes the arming row for the new life
  and the arbitration time key. An action on a known terminal setup has no
  effect or event. An unknown setup ID raises `ValueError` naming that ID.

### Order events

`SimResult.events` lists events in processing order for all intent types.
Each event carries its kind, the intent's zero-based position in the input
sequence for `run()` or in submission order for `run_policy()`, and the event
bar. `placed` marks submission. `filled` records
the entry price. Each placed legacy intent has exactly one subsequent terminal
event, either `filled`, `expired`, or `rejected`. A rejection discovered
at fill follows `placed` and records the reason, such as `nonfinite_geometry`,
`nonpositive_risk`, or `gap_invalid`. The combined cap (`max_open=1` for card
runs using StopIntent) emits `skipped_busy` for an intent arriving while the cap is full.
That intent has no placement or terminal event.

For CardIntent, `SimResult.setup_outcomes` gives one terminal event per
setup in setup ID order. The terminal kinds are `filled`, `expired`,
`rejected`, `skipped_busy`, `both_sides` and `cancelled`. `replaced`
records a close action while the same setup remains live. R12 logs each
fill attempt in arbitration order, then skips remaining touches in setup ID
order. Busy and both-sides touch outcomes also use setup ID order. Ordinary
expiries follow touch processing.

Ordinary expiries record their existing bar without a reason. When a run
ends with pending orders, emit `expired` for each in input order at the
last processed bar. The reason is `balance_stop` if a bar was skipped
because the balance was nonpositive, or `end_of_data` when data runs out.
`expired_orders` counts only ordinary expiries.

`closed` records a full close with its price and reason. For `StopIntent` and
`CardIntent` positions, the close reasons are `sl`, `tp`, `max_hold` and
`end_of_data`.

## §7 Slicing and metrics

`engine.slicing` returns one-based slice numbers with end-exclusive row bounds
and applies those bounds to all candle columns. `engine.passes` runs the raw
and HTF-filtered reference simulations independently for each slice, applying
the same bounds to per-bar spread, rollover, and long and short swap arrays. Both
passes use the same slice-local ATR and retain HTF alignment to the first row
of the full dataset.

`engine.metrics` summarizes closed trades and the realized balance after each
simulated bar. `MetricsConfig.parity()` selects the PF band and mean PF policy
from §3. PF sums trade P&L left to right in close order, and mean PF sums
unrounded PFs left to right in slice order. MaxDD seeds its peak with the
starting balance and skips NaN bars. Drawdown input must be finite or NaN (NaN
bars are skipped); an infinite balance or a start balance that is not finite and
positive raises ValueError (D-072). Worst maxDD is the largest slice maxDD.
Equity maxDD applies the same rule to `SimResult.equity`. `trade_stats` reads closed trades in close order and reports count, win rate (net P&L > 0), average winning and losing R, expectancy R, breakeven win rate |avg loss R| / (avg win R + |avg loss R|), sample SD of R, t = expectancy / (SD / √n), required trades ⌈4 · (SD / expectancy)²⌉ when expectancy > 0 and SD > 0, and pooled PF over all trades with no band (at least one win and no losses → infinite, flagged; no wins and no losses → NaN). A sample is adequate when n ≥ 30 and t ≥ 2 (`StatsConfig.default()`). Production results are read in R; `MetricsConfig.parity()` serves parity only (D-074).
`trade_stats` and `excursion_r` compute every value exactly from the float inputs in rational arithmetic and round each reported float once, square roots included; a value beyond the float range raises ValueError (D-074).

## §8 Random-entry baseline

`engine.baseline.random_baseline` runs the strategy once and uses closed-trade
expectancy R from `trade_stats` with `StatsConfig.default()` as the strategy
score `s`. A NaN strategy score raises `ValueError`. Match the count `n` of
strategy intents at or after `start_bar` and take their direction and risk
fraction pairs in input order. Eligible bars are in ascending order from
`start_bar` through the penultimate candle, with finite, positive ATR. Fewer
than `n` eligible bars raise `ValueError`.

Generate `k` child seeds with `SeedSequence(root_seed).spawn(k)`. For each child,
use `default_rng` to choose `n` eligible bars without replacement and sort the
chosen bars. Next draw a permutation of the `n` pairs and assign them to those
bars in order. For an assigned bar `i` with pair (direction, risk fraction),
let `entry = float(close[i])`, `a = float(atr[i])` and `sign` be +1 for long
and −1 for short. Submit a market intent with `limit_price=None`, that
direction and risk fraction, `stop_loss = entry - sign * (a * stop_atr_multiple)`,
`tp1 = entry + sign * (a * tp1_atr_multiple)` and
`tp2 = entry + sign * (a * tp2_atr_multiple)`, using the shared candles, ATR
and simulator configuration.

Calculate each baseline score with the same closed-trade expectancy. Treat a
NaN baseline score as positive infinity for the median and comparisons. The
median is `statistics.median` of the `k` scores after that substitution, the
mean of the two middle values when `k` is even.
Count `c` baseline scores greater than or equal to `s` and report the p-value
`(1 + c) / (k + 1)`. The strategy beats the baseline median when `s` exceeds
that median. An edge additionally requires `(1 + c) × 20 ≤ k + 1`, the exact
form of p ≤ 0.05 (D-076).

## §9 Cost stress (D-077)

`engine.cost_stress.stressed_costs(costs)` returns a new `CostModel` with
factor 2 on spread (scalar or per-bar array), slippage, commission per lot,
and negative swap rates. For a per-bar swap array, double each negative
element and keep each zero or positive element. Scalar swap credits, zero
rates and the rollover mask are unchanged. A doubled value must be finite
or the function raises `ValueError`.

`engine.cost_stress.cost_stress(candles, intents, atr, config)` runs the
simulator twice with the same candles, intents and ATR: once with `config` (×1)
and once with its costs replaced by `stressed_costs(config.costs)` (×2). It
returns both `TradeStats` (`StatsConfig.default()`), both `stopped_at_bar`
values and `passes`. `passes` is true only when the ×2 expectancy in R is
greater than zero and the ×2 run did not stop on balance; a NaN expectancy
fails. A config with no cost that ×2 increases raises `ValueError`. This occurs
when there is no positive spread, slippage or commission, and neither side
has a negative swap rate at a marked rollover bar. The unit is the run the
caller supplies; per-slice results are informational. The random-entry
baseline (§8) runs at ×1. Swap is part of R and is not reported separately.

## §10 Clock map and D1/W1/H4 bars

`engine.clock` maps the naive bar-open labels of `XAU_1h_data.csv` and
`XAU_1m_data.csv` from the MT4 broker server clock to ET (D-111, see §5 Data
and indicators).

- Before raw `2020-10-25 00:00`, subtract seven hours without consulting a
  timezone database. From that cutoff onward, interpret the raw label as
  `Europe/Athens` wall time and convert with `zoneinfo` to `America/New_York`.
  The result is naive ET wall time. Raise `ValueError` for an ambiguous or
  nonexistent Athens label, or one that maps to the weekend closure from
  Friday 17:00 ET inclusive to Sunday 18:00 ET exclusive.
- An H1 open at or after 17:00 ET belongs to the following calendar date.
  That date keys D1, so a Sunday evening open belongs to Monday. W1 covers
  Monday–Friday session dates and uses that Monday's date as its key.
- `build_h4` exposes `session_dates`, a NumPy `datetime64[D]` array with
  the D1 key for each H1 row. `session_dates_at(session_dates, indices)`
  maps an integer index array to dates with the same shape, for example to
  recover the session dates of entry fills. It raises `ValueError` for
  non-integer, negative, or out-of-range indices.
- The builder raises `ValueError` unless ET H1 opens are strictly increasing
  and on whole hours with zero minutes, seconds, and microseconds. With
  whole-hour opens, the latest possible H1 open on a D1 session date is
  16:00 ET, so every constituent has closed by the scheduled 17:00 ET close
  of its D1 and W1 bars.
- H4 groups H1 bars by session date and block index
  `k = ((ET open hour − 17) mod 24) // 4`, where `k` ranges from 0 to 5.
  Block `k` opens at 17:00 ET on the day before the session date plus
  `4k` hours. The six ET opens are 17:00, 21:00, 01:00, 05:00, 09:00,
  and 13:00. Block 0 normally contains the 18:00, 19:00, and 20:00 opens
  because of the daily break. A valid Mon–Thu 17:00 open joins block 0 of
  the next session.
- Each D1, W1, and H4 bar has the first H1 open, highest high, lowest low,
  last H1 close, summed volume, inclusive zero-based first and last H1
  indices, and `n_h1`. H4 also has the session date (`period_start`),
  `block_index`, and `scheduled_close`. Empty periods are omitted. Partial
  periods retain their actual `n_h1`.
- H1 bar `i` closes at its ET open plus one hour. `last_closed_d1[i]` and
  `last_closed_w1[i]`, along with `last_closed_h4[i]`, point to the latest
  represented period in the corresponding timeframe whose scheduled close
  is at or before that H1 close, or `-1` if no such period exists. The D1
  close is 17:00 ET on the session date. The W1 close is 17:00 ET on that
  week's Friday. H4 closes four ET wall-clock hours after its scheduled
  open, with block 5 closing at 17:00 ET on the session date. US DST
  transitions occur on Sunday at 02:00 ET during the weekend closure.
  Outages and early closes leave scheduled times unchanged.

### Minute bars

- `build_minute_bars(m1, minutes)` accepts M1 `Candles` and an integer width
  of 5, 15, 30 or 60 minutes. Other values, including booleans and floats,
  raise `ValueError`. Each left-closed bucket starts at the raw bar-open
  label floored to that width. Take the first open, highest high, lowest
  low, last close and summed volume. Omit empty buckets and keep partial
  buckets with their actual observed row counts (D-115).
- The frozen `MinuteBars` result stores the bucket width as `minutes` and
  holds read-only columns. Its `candles`
  hold raw bucket starts (`datetime64[m]`), OHLCV (`float64`) and the input's
  `volume_kind`, `timezone` and `source_sha256`. `n_m1`, `first_m1` and
  `last_m1` are `int64` columns for the observed counts and inclusive
  zero-based M1 row indices. `et_open` is the ET bucket start, and
  `scheduled_close` is `et_open` plus the bucket width even for a partial
  bucket. Both are `datetime64[m]`. `session_date` is `datetime64[D]` and
  uses the next calendar date when `et_open` is at or after 17:00 ET (D-115).
- Call `raw_to_et` once per distinct raw hour and apply its offset to that
  hour's minutes. Raw flooring requires whole-hour offsets. Check with
  vectorized operations that each M1 row's ET floor equals its raw bucket's
  ET open. Raise `ValueError` on misalignment or an invalid clock label,
  including weekend closure or ambiguous or nonexistent Athens time (D-115).
- `last_closed_minute_bar(bars, et_times)` accepts any fixed `datetime64`
  unit and compares at minute resolution by flooring queries to whole
  minutes. It returns an `int64` array with the same shape and order as the
  query times. For each time it returns the index of the latest bar whose
  `scheduled_close` is at or before that time, or `-1` when no bar has closed
  or the query is `NaT`. Unsupported dtypes raise `TypeError`, and queries
  outside the `int64` minute range raise `ValueError` (D-115).

## §11 Card signals

D-086 and the R11c research package define the candle-only primaries
H-041@R11, H-042@R11, H-043@R11, H-044A@R11 and H-044B@R11.

### H-001 three-bar swing

- Compute state after each bar on H1 and on the ET H4 and D1 bars from §10. State
  starts undefined (0). With at least three previous bars, a high strictly
  above their highest high is an up-break and a low strictly below their
  lowest low is a down-break. One break sets the direction (UP = 1,
  DOWN = −1). Neither break preserves the state.
- An outside bar breaks both levels. From UP or DOWN, it turns the state
  only when its close moves strictly in the new direction relative to
  the previous close. From undefined, a higher close sets UP and a lower
  close sets DOWN. Mark an outside bar that leaves the state unchanged.
- A pivot low is the minimum low from the turn to DOWN through the turn to
  UP, inclusive. A pivot high is the maximum high from the turn to UP
  through the turn to DOWN, inclusive. An extreme tied across several
  bars uses the first index. The opposite turn confirms the pivot. For H4
  and D1, the confirming bar is visible when its scheduled close is at or
  before the H1 signal bar's close.

### Common signal rules

- Bullish means close > open, bearish means close < open, and a doji has
  neither colour. Range is high − low. A zero-range bar qualifies as
  neither a trend bar nor a signal bar.
- At each signal bar s, use its Wilder ATR(14) with the production seed.
  A NaN ATR suppresses the signal. On bid prices, enter long at
  high(s) + 0.02 × ATR(s) with a stop at low(s) − 0.02 × ATR(s).
  Enter short at low(s) − 0.02 × ATR(s) with a stop at high(s) + 0.02 × ATR(s).
- The H1 swing state after the setup's anchor must be UP for a long or
  DOWN for a short. An undefined state suppresses the signal. If a card
  qualifies in both directions on the same bar, emit both (long before short)
  and count one conflict for that card; candle-only detection does not resolve it.

### H-045 Quasimodo recognition (D-133)

Use chronological raw bid OHLC with finite prices, a low at or below both
open and close, a high at or above both, and strictly increasing, non-NaT
timestamps. Invalid data raises `ValueError` with the zero-based row. Ignore
volume and count observed rows across gaps. For a buy, apply the rules below
to `(-open, -low, -high, -close)`, swap high and low pivot kinds, and reflect
the prices back. Detection and order-level arithmetic use exact comparisons
on binary64 values. Let A(i) be finite positive Wilder ATR(14) at row i
([§5 R12 card inputs](#r12-card-inputs)).

- Merge confirmed H-001 highs and lows by confirming close. Three consecutive
  events H, L, HH identify a sell Quasimodo when HH > H. Let h, l and j be
  their extreme rows and k the HH confirmation. Opposite events can share
  an extreme row. Repeated kinds or two confirmations at one close are
  invalid. QML = H and F = L. Completion b is the first row after j with
  low < L. Replay j+1 through k at the close of k, retaining an earlier b
  and making completion visible at max(k, b).
- For an adjacent engulfing pair c1, c2, require c1 > j and c2 <= b when
  b exists. A bearish Marubozu has close < open, body >= 0.7 × range and
  range >= A(i). Body is the absolute difference between open and close.
  The c2 bar must be a bearish Marubozu at A(c2) and close below low(c1).
  The zone top is max(high(c1), high(c2)). The bottom is low(c1) unless
  c1's lower wick is strictly longer than its body, in which case use
  min(open(c1), close(c1)). A wick extends from the adjacent body edge
  to the bar extreme.
- Select the first such pair whose closed zone intersects the closed band
  H ± 0.25 × A(c2). It is visible at max(k, c2). Test its width against
  0.5 × A(c2), inclusive. Its follow-through is strong if row f = c2+1 is a
  bearish Marubozu at A(f) and weak if it fails. Strength is visible at
  max(k, f). A missing f or unavailable required A(f) leaves strength
  unknown. A wide or weak pair fixes selection and suppresses the setup.
  An earlier potentially decisive pair with unavailable A(c2) suppresses
  the setup as well. Type is 1 or 2 when high(c2) > high(c1), for bullish
  or bearish c1 respectively. The types are 3A or 3B when high(c1) >
  high(c2), in the same colour order. Leave equal highs or a doji c1
  unclassified.
- H-045@R12 (variant C), H-045B@R12 and H-045D@R12 require a clean break.
  It opens above L and closes below L on b and is a bearish Marubozu at A(b).
  C and D also require an FTR witness and a fakeout. An FTR witness is a positive-range row
  i strictly between j and b with high >= H − 0.25 × A(i) and an upper
  wick at least half its range. Use the first passing witness. A fakeout is
  a confirmed pivot high whose extreme row p is strictly after b, whose
  high is inside the closed F ± 0.1 × A(p) band and whose close is below F.
  Read it on its confirming close. The first fakeout decides C and D arming.
  If an earlier potentially decisive fakeout needs unavailable ATR,
  suppress the setup. If required ATR is unavailable and there is no
  independent passing witness for the predicate, record the reason.

#### H-045D prior-high recognition

Use the 50 observed rows from j−50 through j−1. Require the full window.
At k, consider same-kind pivot events with extremes in this interval and
confirmations at or before k. Require two distinct events whose extreme
prices lie in the closed H ± 0.25 × A(k) band. Apply these same tests to H.
Read A(k) only when there are enough candidates for the band to decide.

#### H-045E fakeout-break recognition

Use the same completed QM, strong MPL and fakeout predicates. E skips the
clean break and FTR gates. At each eligible close t, use the latest
qualifying fakeout confirmed strictly before t. A bullish Marubozu at A(t)
must close strictly above that pivot's high. A newer qualifying fakeout
supersedes prior anchors. Keep newer unknown-ATR fakeouts as possible
latest anchors. A direction and body that pass and a close above any
possible latest anchor require A(t). If its range qualifies but the latest
anchor is unresolved, the setup ends on t. Unavailable required A(t) also
ends the setup on t. If every possible anchor fails the close test, wait.

### H-046 mid-zone recognition (D-134)

H-046@R12 recognizes H1 drop-base-drop supply and mirrored rally-base-rally
demand. Use the H-045 raw bid OHLC and time validation and exact binary64
comparisons. Let A(i) be finite positive Wilder ATR(14) at observed row i.

- Scan every adjacent pair c1 = c2−1 and c2. Use c2's direction, with
  bearish for sell and bullish for buy. Scan pairs that share rows. Apply
  the [H-045 Marubozu, strict close break, bounds and type rules](#h-045-quasimodo-recognition-d-133)
  to the adjacent pair. The width must be at most 0.5 × A(c2). A doji c1
  is allowed. Keep every directional body and strict break as a witness
  even when it fails a later gate.
- Require ten observed rows ending at c1−1. For sell, the maximum high on
  those rows minus close(c1−1) must be at least A(c1−1). For buy, require
  close(c1−1) minus the minimum low to be at least A(c1−1). Missing history
  or ATR suppresses the setup.
- At f = c2+1, require a Marubozu in the same direction at A(f). Keep a
  determinate failure as weak. Keep an absent f or unavailable required
  ATR as unknown. Weak and unknown witnesses do not form primary zones.
- Freeze the H-001 state after processing f. Sell requires DOWN and buy
  requires UP. Retain opposite and undefined states separately. The leg-in
  witnesses are linked at c2, and the follow and trend witnesses are visible
  at f. Evaluate primary vetoes in order of leg history and size, c2 ATR
  and range, width, follow-through, then trend.

### H-054 zone-strength recognition and grades (D-135)

H-054 uses chronological raw bid OHLC, the shared input validation in §5
and exact binary64 comparisons. Let A(i) be finite positive Wilder ATR(14)
at row i. Rows are zero-based. Reflect OHLC to (−O, −L, −H, −C) to exchange
support and resistance.

- At every d ≥ 2, retain a base candidate when C[d] breaks the two-row
  high–low envelope strictly. Test suffixes of length 2 through min(10, d),
  each ending at d−1. Select the longest width ≤ A(d−1), then require C[d]
  strictly above its top for support or below its bottom for resistance.
  The selected envelope fixes the zone edges at f = d. Keep all tested
  suffixes, widths and first extrema rows, the decision close and ATR.
  Recognition vetoes in order are `base_atr_unavailable`,
  `base_no_valid_width` and `base_no_departure`.
- At f = v+5, a V support candidate has L[v] strictly below each other
  low in v−5 through v+5. Require both the greatest high in v−3 through
  v−1 minus L[v] and the greatest high in v+1 through v+3 minus L[v] to
  be finite and ≥ A(v). Mirror for resistance. The zone is the full range
  of v. Keep the isolation window, both move witnesses, and A(v).
  Recognition vetoes in order are `v_atr_unavailable`, `v_into_failed`
  and `v_out_failed`. Only full windows produce V candidates.
- Time grade uses 1, 2–5 or 6–10 zone rows, with a pooled 1–5 split.
  For g = d−1 or v, classify departure at g+3. Strong requires a signed
  close-to-close move from g to g+3 ≥ 1.5 × A(g) and at least two bodies
  in g+1 through g+3 with positive high–low range and absolute body ≥
  0.6 × range. Body direction is unrestricted. Missing or nonfinite
  required facts leave the grade unknown.
- A raw revisit is a consecutive run of hit rows after f, with support
  low ≤ top or resistance high ≥ bottom. Count episodes in start-row
  order for the first, second and third-or-later splits. Observe through
  f+100 or the horizon, including rows after the order has ended.
  For a return row t, keep the favourable extreme and its first witness
  row in g+1 through t−1. Divide signed excursion from the proximal edge,
  floored at zero, by A(f). Grades are < 2, [2, 4] and > 4. Calculate
  these witnesses at each raw revisit start and the first executable
  return. A missing or nonfinite ratio leaves the distance grade unknown.
### H-054B absorbed-retest recognition (D-135)

- Use the same base and V origins. During the observed life after formation,
  an idle resistance zone starts a touch on raw high ≥ bottom. Before
  arming, raw close > top breaks the zone before touch or pivot processing.
- Use the next confirmed [H-001](#h-001-three-bar-swing) pivot low with
  extreme row p at or after the touch and confirming row q strictly after
  it. The confirming row cannot start another touch. The rejection R is
  bottom − low[p], a signed raw price distance. Keep the touch, extreme,
  confirmation and pivot-leg lookback witnesses.
- Only the first three completed rejections can qualify. Require strictly
  R1 > R2 > R3. If this fails, the zone still blocks same-side overlap until
  break or the end of its original 100-row life. For support, mirror the
  touch (low ≤ top), break (close < bottom), pivot high and distance
  high[p] − top.

### H-055 and H-056 Damir box recognition (D-140)

- Read chronological raw bid candles with strictly increasing timestamps
  and finite, ordered OHLC. Empty input gives no candidates. Use observed
  rows and production Wilder ATR(14), seeded from true ranges at rows
  1 through 14. Detection uses unrounded binary64 prices and ATR, with
  the expressions evaluated as written and no epsilon or price-grid snap.
  `detect_damir_boxes` accepts optional `PreparedDamirInputs` built by
  `prepare_damir_inputs` from the same `Candles` instance.
- Merge [H-001](#h-001-three-bar-swing) pivots in confirmation order and
  slide across every four consecutive confirmations A, B, C and D. A
  rally is high, low, high, low. A drop is low, high, low, high. Repeated
  kinds or simultaneous confirmations invalidate a quartet. Pivots may
  share an extreme row and consecutive quartets may share pivots. Record
  the zero-based quartet ordinal as its stable ID and A's extreme row
  as its origin. The quartet becomes visible at D's confirmation row f.
- At f require finite positive ATR A(f). Both `abs(A.price − C.price)`
  and `abs(B.price − D.price)` must be at most `0.5 × A(f)`. Use the
  greater of the two highs for top and the lesser of the two lows for
  bottom. Require `A(f) ≤ top − bottom ≤ 6 × A(f)`. The two defining
  pivots of each kind provide the two edge touches in H-056.
- Use [live zone admission](#r12-live-zone-overlap-d-131) in ascending
  order of confirmation row, origin row and ID. Any closed-interval
  intersection with a live admitted box, including an edge touch,
  suppresses formation across both orientations. Resolve ends at a close
  before admitting candidates at that close. A suppressed quartet never
  blocks another candidate or forms later.
- The `first_break` profile ends at the first row k after f whose close
  is strictly below `bottom − 0.1 × A(k)` or strictly above
  `top + 0.1 × A(k)`. A missing or nonpositive A(k), a close on the
  threshold or a wick alone leaves the box live. Formation and liveness
  are independent of trade eligibility.
- The `two_close` profile ends on two consecutive rows after f with
  closes strictly beyond the same raw edge. A close inside or on either
  edge clears the run. A close beyond the opposite edge starts a new run
  of one. This profile uses only closes after formation. Both profiles
  record the end row and side when observed and have no expiry.
- Share one H1 `first_break` population across H-055 hypotheses. Use a
  separate population for D1 and a separate H1 `two_close` population for
  H-056 and H-056V. Each detection records the status of every quartet
  through geometry and admission.

### H-041 failed congestion breakout

An inside bar closes within the previous bar's range, including both edges.
Congestion is a run of at least three consecutive inside bars. The first bar
after that run breaks out when its close is strictly outside the immediately
preceding bar's range. The anchor is the bar before the breakout. The next
bar signals in the opposite direction to the breakout if its candle colour
matches that direction. Its strength is `strong` for a body at least as large
as the breakout body, `medium` for a smaller body above half that size,
or `weak` for a body at most half that size.

### H-042 congestion zone retest

- Fix the zone when the congestion ends. Its bounds are the minimum and
  maximum closes of the inside bars. Live overlapping zones merge,
  including edge contact. The union records its parents and requires a
  fresh breakout on a later bar.
- The first later bar with low > top breaks out long. A bar with
  high < bottom breaks out short. Anchor to the breakout bar and allow
  signals through breakout index + 50. An unbroken zone has no expiry.
- A bar beyond the opposite edge (high < bottom for a long zone, or
  low > top for a short zone) flips a broken zone. This invalidation bar
  becomes the anchor and starts a new 50-bar life for the opposite side.
  A later invalidation kills the flipped zone. A merged zone may flip once.
  Expired and killed zones are excluded from merges. On a bar that fixes a
  zone, process expiry and directional changes of existing zones, then
  merge, then evaluate signals.
- A retest touches when low ≤ top and high ≥ bottom. A long retest needs
  at least one of these patterns. The short predicates mirror the prices,
  colours and wick direction.

  - `engulfing` needs a bearish predecessor and a bullish signal bar with
    open ≤ prior close, close ≥ prior open, and a strictly larger body.
  - `piercing` needs a bearish predecessor and a bullish signal bar with
    open < prior low and close > the midpoint of the prior body.
  - `pin_bar` needs a lower wick at least twice the body and at least
    60% of the range, with any candle colour. The lower wick is
    min(open, close) − low.

- For each side, select the most recently fixed or merged zone among the
  live, broken or flipped, unexpired, touched zones with matching anchor
  state. Include all matched pattern tags and add `merged` and `flipped`
  as applicable.

### H-043 failed counter-trend bars

A trend bar has a body strictly greater than half its range. For a long
signal, find the maximal run of one or more bearish trend bars ending on
the preceding bar. Each run bar needs a range at least half its own ATR(14).
The anchor immediately precedes the run. The signal bar needs a strictly
lower low than its predecessor and must fall outside the bearish trend-bar
predicate. Tag a bullish trend signal bar `full_reversal`. The short signal
mirrors the colours and uses highs.

### H-044 shrinking and growing pullbacks

- For longs, three consecutive bars p1, p2, p3 form a pattern when both
  low extensions are positive. Extension e2 = low(p1) − low(p2), and
  e3 = low(p2) − low(p3). H-044A requires e3 < e2 and keeps the limit at
  low(p3). H-044B requires e3 > e2. Each immediately following bar with
  an extension strictly larger than the preceding one joins and moves
  the limit to its own low. The first non-joining bar closes the pattern
  to further joins.
- The anchor is p1 − 1. Kill the pattern before testing the signal if the
  current high < its limit. A surviving pattern can signal on a bullish
  bar or a bar with a lower wick at least half its range. H-044A can signal
  on p3. H-044B excludes every bar in the pattern and requires a visible
  H4 pivot low at the signal. The pattern's minimum low must be at or
  above that pivot.
- The short predicates mirror prices, extensions, H4 pivots and colour.
  Include every eligible pattern for the side, newest first, with the
  newest pattern's anchor recorded on the signal.

## §12 Card runs

`engine.cards.run_card(card, candles, signals, atr, config)` takes the batch
from `batch1_signals` and runs one card with a fresh policy on `run_policy`
(§6 Simulator). The policy consumes simulator events in order before it
evaluates that bar's signals. It uses the signal's bid entry and stop in a
`StopIntent` for the next bar, with 1% of the sizing basis at risk and a
single full target at 2R. Count each final-bar signal in `no_next_bar` and exclude it
from lifecycle selection.

### R12 card simulator configuration (D-137)

The Quasimodo base, H-045@R12, H-045B/D/E@R12, Midzone H-046@R12 and H-054A/B@R12 runs
require the [D-089 preset](#execution-costs-and-preset-d-089) for every
non-cost field, including `gap_fill="at_open"`, `max_hold_bars=None`,
`start_bar=0`, `stop_on_ruin=False` and `digits=2`. The default charges
spread and slippage. Use `card_sim_config` to supply spread, slippage,
commission, swap and rollover, including full H1 costs built with ET session
dates from `build_h4` and ×2 cost stress. Both type and value must match the
preset, including within nested dataclasses. A mismatch raises `ValueError`
naming the first mismatched top-level field in `SimConfig` declaration order.

### R12 live zone overlap (D-131)

Apply this rule separately to card zones within each versioned hypothesis.
Controls follow their own formation rules. Batch-1 H-042 uses the congestion
merge in §11 Card signals.

- Process candidates by ascending `(form_bar, origin_bar, setup_id)`.
  `form_bar` is the bar at whose close the zone exists. `origin_bar` is the
  earliest defining bar. The nonnegative integer setup ID is unique within
  the hypothesis.
- Reject formation when an earlier formed, live zone on the same side
  intersects the candidate's closed price interval. For candidate `N` and zone
  `Z`, intersection means `N.bottom <= Z.top` and `Z.bottom <= N.top`. Use
  exact binary64 detection levels. Edge contact counts, and any positive gap
  separates the intervals. Opposite-side zones can form independently. A
  rejected candidate never blocks later formation.
- `end_bar` is the first bar on which the zone stops being live. Use the bar
  of its order's first executable touch, the close that reads its card cancel
  or expiry, or the last bar of its life, whichever comes first. Use `None`
  for a zone live through the available data. A previously formed zone can
  block at a candidate close only if its end is `None` or
  `N.form_bar < Z.end_bar`. Resolve touches and close-based ends on that bar
  before testing formation at the close. The card provides its own lifecycle.
- For touch-based ends, use the simulator's
  [R12 executable touch](#r12-card-entries-d-117-d-120) on the order level
  after `round_order_level` (D-130). Start on the bar after arming and include
  the last eligible bar. T3 uses executable bid or ask and includes equality.
  The touch ends liveness on that bar for every terminal outcome, including
  fill, busy skip, both-sides conflict, loss of arbitration, and rejection.
- Convert bounds with builtin `float` and require finite `bottom <= top`.
  Zero-width intervals are valid. Side must be `long` or `short`. Bar indices
  are nonnegative integers, with `origin_bar <= form_bar` and
  `end_bar >= form_bar` whenever supplied. A zone with `end_bar == form_bar`
  never blocks. Invalid candidates or duplicate setup IDs raise `ValueError`.

### H-045 Quasimodo base and primary (D-133)

`engine.cards.engulfing.detect_engulfing_pair` returns the adjacent pair's
exact bounds and type for a side, given the raw bid candles, c2 row and ATR.
`engine.cards.quasimodo.detect_quasimodo(candles)` returns immutable
recognition facts for both sides with their visibility closes. The
detector keeps every qualifying triple, including QMs without a cluster
and weak clusters. Empty input produces empty results.

`run_quasimodo(candles, detection, *, hypothesis, config)` takes the same
Candles instance and runs one independent lifecycle. Accept `"base"` for the
reference population, `"H-045@R12"` for variant C, `"H-045B@R12"` for the
SR flip, `"H-045D@R12"` for the prior-high variant and `"H-045E@R12"` for
fakeout-break arming. The base is outside the hypothesis family. Other names raise
`ValueError`. The run returns
one record per triple with the hypothesis, formation and end rows, eligibility
or suppression reason, fakeout and swing history, exact submitted levels and
linked simulator events.
The first pivot's extreme row is retained as the zone origin and earliest
defining row. Use the HH confirmation row as the stable card ID.

- A waiting reason has no decision row and requires that no terminal veto
  is visible at the data horizon. A structure break before arming that
  precedes a decisive cluster or completion verdict is recorded on the
  violating close, or on the head confirmation if replayed. A decisive C
  break or FTR veto is visible on the completion close. These decisions
  preserve the raw completion and cluster observations.
- In each run, `fakeouts_at_arm` contains the fakeouts confirmed through
  the arm row inclusive. `fakeouts_before_touch` contains those fakeouts
  and later confirmations strictly before the first executable touch. For
  an untouched order, include confirmations through its terminal row. For
  a setup without a placed order, include confirmations through its
  decision row, or through the data horizon while still waiting. Store
  extreme and confirmation rows in confirmation order and keep candidates
  with unavailable ATR as unknown. `post_completion_swings` retains both
  kinds of H-001 swings confirmed strictly after b through the same cutoff.
  The first fakeout still determines C arming.
- Apply [D-131 overlap](#r12-live-zone-overlap-d-131) independently to the
  physical zone of each width-valid strong cluster. Form at max(k, f).
  An incomplete QM can end on the first high strictly above HH after j
  or at c2+50. Completion while live changes the end of life to e = b+50.
  The incomplete timeout wins when it and completion are visible together.
  Incomplete zones that have ended cannot form later. A completed zone
  ends on the first executable order touch, cancel, definitive pre-arm
  rejection or life end. Resolve simulator touch and expiry events and
  existing card ends before formation at the close.
- Base arms at a = max(k, b, f). C arms on the first fakeout confirmation.
  Read follow-through first when it coincides with arming. Before submission,
  veto any high > HH on j < i < a, any high >= zone bottom on f < i <= a,
  or a close > HH on a. Require a < e and a subsequent observed row.
  Submit a limit at the zone bottom with SL = HH + 0.05 × A(a) and TP =
  minimum low on b through a inclusive. Require exact SL > entry > TP.
  Use 1% risk and fixed levels. Submit raw levels to `CardIntent` for
  [simulator rounding (D-130)](#r12-card-entries-d-117-d-120).
- Submit every eligible order in formation-key order for life e − a, from
  a+1 through e inclusive. Cancel a resting base or C order with a close
  > HH from the next row. A touch on the cancel row takes precedence. Use actual
  simulator outcomes for touch and expiry and let the simulator arbitrate
  orders. T1 suppression ends those zones on that close without a second
  formation pass.

#### H-045B SR flip (D-146)

- Reuse confirmed QM and strong physical MPL observations, including the
  completion bar's ATR. Require O[b] > F, C[b] < F and bearish Marubozu at
  b, where F = L. FTR and fakeouts remain evidence for B.
- B arms at a = max(k, b, f). Require high < F on b < i ≤ a and preserve
  the first raw violation with visibility at max(k, b, i). The structure
  veto remains high > HH on j < i < a. Overlap uses the closed physical
  MPL interval even though B enters at F. Cancel on a close strictly
  above the zone top, both at arm and while resting. Touch and ordinary
  expiry precede resting close cancel.
- B uses e = b + 50. Require a < e and a subsequent observed row.
  Submit with `pending_bars=e−a` for observed rows a+1 through e inclusive.
  Timestamp gaps add no life rows.
- Submit at raw F with stop = zone top + 0.05 × A(a), fixed through all
  replacements, and target = min(low[b..a]). Use finite raw SL > F > TP.
  Record `no_positive_reward_target` for invalid reward and
  `invalid_geometry` for a bad stop, keeping both witnesses when both are
  invalid. Record `no_next_bar` for an otherwise viable arm at the horizon.
  Buy mirrors the sell rules with reflected bid prices and the physical
  zone bottom. Executable price and geometry checks stay in the simulator.
- At a surviving resting close u, use the same strict raw target improvement
  and residual-life calculation as H-046. Replace for a new extreme only
  when u < e and another row is observed. Close cancel takes precedence.
  Keep the ID, raw entry, raw stop and risk, and reset priority to u even
  when the rounded target stays on its original tick. The first touch sees
  the target through the preceding row, and a fill fixes it.
- Variant records extend the shared record with readiness, the first raw
  return, arm geometry and ATR row, exact replacements, target provenance
  and the first terminal event following placement. Replacement and
  position-close events do not end a resting order's history. Horizon
  cleanup retains its simulator event and leaves the logical zone end unset.

#### H-045D previous highs

Require the prior-high gate as of k and the primary clean break and FTR.
The first fakeout decides arming once the strong MPL and completion are
visible. A decisive unknown first fakeout ends the setup. The variant
record retains window bounds, candidate and matching pivots and the A(k)
witness. An examined full window uses min(h, j−50) for gap provenance
and h for D-131 formation order.

#### H-045E fakeout-break arming

Use the first decisive trigger once the strong MPL and completion are
visible. Test pre-arm gates through that close and use up the trigger
whether placement succeeds or is vetoed. A same-close fakeout can appear
in `fakeouts_at_arm` and becomes anchor evidence for later closes. The
variant record retains the trigger row, raw close, A(t), preceding known
anchor and newer unknown anchors, raw freshness veto and first executable
return. A resting order's first executable return uses up the setup,
including when arbitration or fill validation prevents a trade.

#### H-045D and H-045E order lifecycle

Use the shared D-131 physical zone and the primary entry, stop, fixed target
and head-close cancellation. Require high < zone bottom on f < i ≤ a and
veto a high > HH on j < i < a. Both variants use e = b + 50, require a < e
and a subsequent observed row, and submit with `pending_bars=e−a` for
observed rows a+1 through e inclusive. Life wins when a = e. An otherwise
viable final-row arm records `no_next_bar`. At a, require finite raw SL >
entry > TP and record `invalid_geometry` if this check fails. The first
touch or ordinary expiry takes precedence over a resting close cancel.
Variant records link the first terminal event after placement and use the
shared history cutoffs. Buy applies the reflected rules above.

#### H-045 @R12 cluster-free controls

Use every consecutive strict QM triple detected from raw bid candles. Keep
the head confirmation as the setup ID and the shoulder as the formation
origin. A completed QM is visible at v = max(k, b). The control branches use
their clean break, FTR, prior highs and fakeout rules with the QML substituted
for the physical zone. C and D arm at the later of v and the first eligible
fakeout confirmation. E uses its first decisive trigger at or after v, with a prior
confirmation for its anchor. B requires the clean break and arms at v.
The cluster-free base claim cohort also arms at v and uses the base rules.
Engulfing-pair evidence and follow-through do not enter the control gates.

Require finite positive ATR and positive raw range on the arm row a. Veto
structure breaks on j < i < a and raw QML touches on b < i ≤ a.
B also vetoes raw F returns on b < i ≤ a. Require a < b + 50 and a following
observed row. For a sell, submit a QML limit, stop at HH + 0.05 × ATR(a),
and target at the lowest low on b…a. Cancel on a close above HH.
For B, submit at F with a stop at QML + 0.05 × ATR(a) and cancel on a close
above QML. B improves the raw target on surviving closes, replacing within
the remaining life and preserving the simulator setup ID. A touch uses the
target in force before that row. Require finite strict sell geometry
SL > entry > target and mirror prices and inequalities for buys.

Each selected armable control forms a D-131 point [QML, QML] at v in
its own replay. Exact same-side equality overlaps even while the older
point is waiting to arm. Use formation order (v, h, k). Retire old points
at their first executable touch, expiry or cancellation before admitting
new points. Queue arms and actions in formation order within their close
phase. T1 suppression consumes the point, with no second admission on
that close. Keep the card simulator's quote, grid, fill, sizing, cost and
position rules. Touch and expiry precede a surviving order's close cancel.

### H-046 mid-zone run (D-134)

`engine.cards.midzone.detect_midzone(candles)` returns immutable recognition
facts. `run_midzone(candles, detection, *, config)` requires the same Candles
instance. Empty data produces empty results.

- Form strong, aligned zones on f with `origin_bar=c1−10` and `setup_id=c2`
  under [D-131](#r12-live-zone-overlap-d-131). Retire earlier zones on their
  terminal touch, rejection or expiry before filtering new zones at that
  close. A same-close submission veto ends the admitted zone on f. Apply
  simulator T1 without a second formation pass. A horizon cut before expiry
  keeps the logical end unset and retains the simulator's expiry event.
- At f close, submit a 1% risk sell limit at the zone bottom, stop at
  top + 0.05 × A(f), and target at the minimum low on c2 through f. Mirror
  for buy using the top, bottom − 0.05 × A(f), and maximum high. Require a
  subsequent row, finite levels, positive stop distance and positive reward.
  Send exact levels for [D-130 rounding](#r12-card-entries-d-117-d-120).
- The first eligible touch is on f+1. Sell uses bid high and buy uses ask
  low against the rounded entry. An executable return consumes the order,
  including busy skips, conflicts and rejections. An untouched order
  expires after the touch opportunity on e = f+50. Gaps do not use up rows.
- At a surviving order's close t, a strictly lower raw low for sell or a
  strictly higher raw high for buy replaces the raw target if there is a
  subsequent eligible row. Pass the original raw entry and stop, the new
  target and `pending_bars=e−t` to `ReplaceOrder`. Keep the setup ID and reset
  time priority to t. A fill on j uses the extreme through j−1 and fixes
  the target at the fill. H-045B shares the target improvement and
  residual-life calculation. There is no primary close-through cancellation.
- The result retains both leg-in and leg-out extremes, witness closes,
  ATRs with their rows, strength and trend. Lifecycle records carry decision,
  formation, arm and end rows, exact intents and replacement actions, and
  linked simulator events with placement and terminal outcomes.

### H-054A zone-strength run (D-135)

`engine.cards.zone_strength.detect_zone_strength(candles)` returns
immutable ATR and observations. `run_zone_strength(candles, detection, *,
hypothesis, config=None)` selects `H-054A@R12` or `H-054B@R12` on the same
Candles instance. Each run has independent formation, orders and positions.
Empty input is valid.

- Form zones separately for each versioned hypothesis via
  [D-131](#r12-live-zone-overlap-d-131). Sort by (f, physical origin,
  setup ID), using origin d−k for a selected k-row base and v for a V.
  The ID is 4 × f + 2 × kind rank + side rank, with base before V and
  support before resistance. Retain the earliest tested history as well.
  Retire prior terminals and determine raw order viability before filtering
  the whole close batch once. An arm veto already known at f due to
  unavailable ATR or invalid geometry sets the zone's logical end to f, so
  it cannot block a later candidate at that close. Submit surviving arms
  to simulator T1. Overlap vetoes stand even when T1 ends an admitted zone
  on the same close.
- At f, place a buy limit at the raw support top, stop at bottom −
  0.05 × A(f), target at 2R and risk at 1%. Mirror resistance with a sell
  limit at the bottom and stop at top + 0.05 × A(f). Require finite,
  ordered raw levels and a next observed row. Otherwise record the arm
  veto and keep an otherwise viable final-row arm as `no_next_bar`.
- Apply [R12 execution](#r12-card-entries-d-117-d-120) from f+1 through
  f+100, including the touch opportunity before expiry on the last row.
  An executable return consumes the order on a fill, busy skip, touch
  conflict or rejection. The order survives a far-edge close on a
  non-executable raw hit. Fill at most once per zone. Grade evidence
  has no effect on orders. Gaps add no rows.
- Each candidate has a lifecycle record with recognition, overlap and
  order dispositions, exact intent, logical end, and linked placement,
  outcomes and simulator ledger. Horizon expiry is recorded with the
  logical end unset. Use executable return distance D and actual rounded
  fill-to-stop distance S in A(f) units for Control A inputs. Retain the
  raw return variant and intended stop distance alongside them.
- Reconcile D-135 counts per side from initial candidates through first
  veto, placement, exclusive order outcome and closed or open fill.
  Separate submission conflicts from resting touches and ordinary expiry
  from horizon expiry.

### H-054B absorbed-retest run (D-135)

- On the third qualifying confirmation a, use Wilder ATR(14) at a. Submit
  a resistance buy stop at top + 0.05 × A(a), SL at bottom − 0.05 × A(a),
  2R from the executable fill and rounded SL, and risk at 1%. Mirror for
  support with a sell stop at bottom − 0.05 × A(a) and SL at top +
  0.05 × A(a). Require finite ordered levels, positive ATR and a < e,
  where e = f+100. The order acts on a+1 through e, including gap fills
  at the worse executable open per [R12 execution](#r12-card-entries-d-117-d-120).
  A viable final-row arm has no placement (`no_next_bar`).
- Use the line y2 + (y3 − y2) × ((t − p2) / (p3 − p2)), with x at the
  second and third extreme rows and y at their prices. Invalid anchors or
  a nonfinite arm projection veto placement (`invalid_rejection_line`).
  A raw close strictly below the buy line or above the sell line at a
  vetoes placement (`line_broken_at_arm`). From a+1 the same test cancels
  a surviving order, effective on the next row. Equality survives.
  Executable touches and ordinary expiry precede the close check.
  Nonfinite live projections raise with the row and zone ID.
- Resolve older zones' terminals, pre-arm breaks, invalid arm decisions,
  line cancels and life ends before the shared [D-131](#r12-live-zone-overlap-d-131)
  formation pass. Submit the viable arms to T1 and retain the pass's
  overlap vetoes. One arm per zone. Horizon labels do not end nominal life.
- The B record adds the completed rejections and any open touch, the
  first-three ruling, arm ATR, line anchors, arm and cancel comparisons,
  and the raw cancel action. Its order events and position use the shared
  ledger. Reconcile the D-135 funnel independently for B long (resistance)
  and B short (support), including `line_broken_at_arm` among the exclusive
  formed-without-placement reasons.

### H-055 and H-055B Damir break-retest runs (D-140)

`engine.cards.damir_retest.run_damir_retest` runs `H-055@R12` or
`H-055B@R12` independently on H1 with the [D-089 preset](#execution-costs-and-preset-d-089).
Each run shares one Wilder ATR(14) and one H-001 swing series with its
`first_break` detector. The preset applies full ET costs by default and
permits overrides of cost fields only.

- A rally box requires A's high minus the lowest bid low of the ten rows
  through A's extreme to be at least `2 × ATR(A)` with full history.
  Mirror the leg test for a drop box. The first break consumes the box.
  H-055 takes a break against the leg-in direction and H-055B a break in
  that direction. For a down break at k, require the lowest bid low on
  k through k+2 to reach `bottom − ATR(k)`. For an up break require the
  highest bid high to reach `top + ATR(k)`. All three rows must be observed.
- A down break uses the latest pivot high S confirmed by k and the first
  pivot low E confirmed after k. Mirror the pivot kinds for an up break.
  E must confirm by w = k+30, have a later extreme row than S, and lie
  strictly beyond the broken edge. Divide the signed price move by the
  difference in extreme rows to get a finite positive break speed. An
  invalid first E rules out the setup.
- Compute the ratio by dividing the raw edge-to-E distance by the rows
  from E's extreme to t and then by the break speed. The first t after
  k+2, E's confirmation and E's extreme, with t ≤ w and ratio < 0.8,
  is price-ready at close t−1. A T3 touch of the rounded edge from k+1
  through t−1 consumes the opportunity. A raw close strictly above the
  midpoint for a sell, or strictly below for a buy, cancels an unfilled
  setup from the next row. A simultaneous pre-arm touch takes precedence
  and both witnesses are recorded.
- Submit an exact limit at the broken edge with 1% fixed-base risk and
  a full target at twice the rounded entry-to-stop distance. The sell
  stop is `top + 0.05 × ATR(k)` and the buy stop is
  `bottom − 0.05 × ATR(k)`. Use the R12 price grid, executable quote
  touches, arbitration and stop-first execution. Rest through w inclusive
  and consume the setup on its first resting touch. A touch or expiry on
  w precedes the close. A viable arm whose next row lies within w but
  beyond the data is `no_next_bar`. Preserve unresolved setups and
  nominal order windows when a data cut precedes their logical end.
- Retain raw box, leg, break and confirmed pivot facts, and eligibility
  with only the leg-in size gate waived. Record all T3 edge touches on
  k+1 through w, including before arming and after any terminal. Retain
  the ratio when defined, its band (below 0.5, 0.5 to below 0.8, or 0.8
  and above), its visibility before the touch and whether 200 rows from
  the touch fit.
- Each H1 control anchor u retains its source rows, ATR(u), raw range and
  the unpadded raw bid extreme from k through u inclusive (lowest low for
  a down break, highest high for an up break), with the earliest row on ties.
- Flag setup, order and trade records, including skipped and discarded
  records, when their span from the earliest defining row through the
  terminal row or observed horizon crosses more than 72 elapsed hours
  between consecutive H1 opens, and provide a report-only per-run view
  filtered by each record's own flag.
- Tag fills by ET session date.

### H-055C and H-055R Damir break runs (D-140)

Select `H-055C@R12` or `H-055R@R12` in
`engine.cards.damir_retest.run_damir_retest` to replay one H1 hypothesis.
Both accept first breaks in either direction relative to the leg into the
box. They share the full leg-in and initiative tests, pinned S and E,
positive break speed, and D-089 execution preset above. Write k for the
break row, w for k+30, e for E's extreme row, and g for its confirmation.

- H-055C trades with the break. Starting at g+1, count consecutive rows
  with raw closes inside the previous row's inclusive high-low range.
  Exclude the reference row. At the third inside row c, compute
  `((max(high[e..c]) − E.price) / (c − e)) / break_speed` for a down
  break, or use `E.price − min(low[e..c])` as the numerator for an up
  break. Test the ratio once per run. It must be strictly below 0.5.
- A qualified C congestion with c < w sends a sell stop at its lowest
  inside wick minus `0.05 × ATR(c)`, or a buy stop at its highest inside
  wick plus that pad. Use the far box edge with the protective
  `0.05 × ATR(k)` pad. Each surviving inside close h before w with an
  eligible following row replaces the same order using the running wick
  extreme, `ATR(h)` and remaining life w−h. Replacement resets the time
  priority even when the rounded entry is unchanged. Missing update ATR
  cancels the order at the close.
- An outside-prior-range close ends a C congestion after the resting
  stop's intrabar chance. An untouched stop cancels at that close, with
  a separate adverse tag for a strict crossing of the opposite running
  wick. On w an untouched stop expires. From k+1, a down-break close at
  or above the bottom or an up-break close at or below the top ends C
  eligibility, including a gap through the box. An untouched cancellation
  can be followed by a distinct congestion while the break is eligible.
  The first executable touch of a resting C order spends the break,
  including a fill, a busy skip, opposing resting touches or an
  arbitration loss. T1 suppresses opposing new arms at the close. A
  suppressed C arm ends its congestion at that close without placing
  an order or spending the break. A later distinct congestion may
  arm while the break is eligible. Existing resting orders and their
  replacements are unaffected by new-arm T1.
- H-055R trades against the break. The first actual close r inside the
  inclusive box on k+1 through w decides the opportunity. Require r ≥
  max(g, k+2), r > e, and the ratio of the close's distance back from
  E, divided by r−e and then break speed, to be at least 0.8. A close
  through the far edge lies outside the interval. An early or failed
  first return exhausts the setup. A qualifying close sends a market
  order for the next executable open, including w+1. Use E minus
  `0.05 × ATR(r)` for a long stop and E plus that pad for a short stop.
  Record `no_next_bar` when that open is beyond the data, and let the
  simulator reject invalid fill geometry as `gap_invalid`.
- C and R use the same tick rounding, quote touches, arbitration and
  stop-first exits as the other R12 cards. Both risk 1% on the fixed
  sizing basis and target twice initial R from the rounded fill and SL.
  Their evidence includes the shared box, break and H1 control anchors,
  C's inside spans, threshold result and order updates, and R's first
  return and decision. Keep simulator setup and exit joins, ET fill
  dates, unresolved horizons and independently gap-filtered setup,
  order and trade views.

### H-055D1 Damir break-retest run (D-140)

Select `H-055D1@R12` in `engine.cards.damir_retest.run_damir_retest` and
pass raw H1 candles. The run calls [`build_d1_w1`](#10-clock-map-and-d1w1h4-bars)
once and executes on observed ET sessions whose scheduled 17:00 ET close
is at or before the final H1 close. Past partial sessions qualify by the
same rule. D1 candles carry scheduled ET close-minute labels, and each
row retains its ET session date and inclusive original H1 source span.

- Apply the H-055 opposite-leg retest rules on a separate D1 first-break
  population using D1 H-001 pivots and Wilder ATR(14) available at the
  scheduled close. Count depth, life, horizon and prospective race length
  in represented D1 rows. A 200-row race includes the touch row.
- Use the next represented D1 row for next-open execution. Default costs
  charge one rollover when the session key changes, with Wednesday
  charged three times and zero rollover on the final row. Apply exits
  before rollover. Tag a fill by its D1 session date, which determines its
  year even if the source H1 open falls on the previous calendar date.
  Cost overrides use the D1 execution row count for vector inputs.
- Use D1 row indices for box extrema, orders, trades and control anchors.
  Their original H1 coverage comes from the retained source spans. Test
  gaps between consecutive original H1 opens from the first constituent
  of the earliest defining D1 row through the last constituent of each
  terminal or horizon row. A gap strictly greater than 72 elapsed hours
  flags the record for the independent gap-filtered views.

### H-055L Damir location run (D-140)

Select `H-055L@R12` in `engine.cards.damir_retest.run_damir_retest` for
H-055 execution on H1 with a D1 location gate. Evaluate location once per
box after the common H1 first-break admission and retain the common
population and liveness.

- At the H1 box-confirmation close, let j be the last represented D1 row
  with scheduled close at or before that close. Require the full
  inclusive D1 range from j−249 through j and finite positive D1
  ATR(14) at j. Use both H-001 pivot kinds whose confirmation lies in
  that range. A pivot's extreme may precede the range.
- For raw pivot price p, compare `max(bottom − p, 0, p − top)` with
  `0.5 × ATR(j)` in binary64. The gate passes at equality. Record the
  nearest pivot, breaking ties by earliest confirmation and then stable
  pivot ID. Retain the D1 row range, ATR and gate reason, including no
  closed session, short history, unavailable ATR, no eligible pivot and
  distance beyond the threshold.
- A location veto prevents production arming and remains in force for
  the leg-in-free flag. The record carries the location decision
  alongside all observed H1 edge touches and their race-fit flags.
  Include the H1 source start of the location lookback and any earlier
  witness extreme when tracing a record's gap span.

### H-055V Damir volume run (D-140)

Select `H-055V@R12` in `engine.cards.damir_retest.run_damir_retest`.
H-055V uses the shared H1 first-break and Edge price rules. The run also
returns `price_twin`, an independent H-055 simulation sharing the H1
preparation, box population and execution costs.

- Require tick volume with valid counts over the entire input series.
  Prepare one volume snapshot per run and use the
  [R12 volume rules](#r12-card-inputs). The result carries the label
  “tick volume, single MT4 feed, broker unknown”. MA20 includes all
  twenty counts ending at the stated row. The means below exclude
  spikes using the exact integer comparison `20 × volume > 3 × sum20`.
- At A's extreme require the mean on `[A−9,A] > MA20[A]`. At the
  confirmation row f require the mean on `[A,f] < MA20[f]`. At the
  first break k require the raw count `volume[k] > MA20[k]`, including
  when the break bar is a spike. These decisions gate V participation
  after the shared box admission and break recognition.
- After price readiness, for each otherwise eligible row t require at
  least one row in `[e+1,t−1]` and compare its prepared mean strictly
  below `MA20[t−1]`, where e is E's extreme row. Equality fails every
  volume gate. Unavailable MA20, unknown spike status or an empty mean
  fails the corresponding gate.
- The gate known at close t−1 applies to all of t. Process actual
  resting touches on t before its close decisions. A failing gate
  cancels a surviving order before the next observed eligible row.
  A later pass may re-arm the same logical setup with a new simulator
  ID and arm time, with pending life from the next row through w.
  Continuous passes preserve the resting order and its priority.
- T3 touches before price readiness consume the opportunity. After
  price readiness, executable touches on volume-ineligible rows are
  retained as evidence and leave the logical setup live. The strict
  midpoint close and the end of w still apply during suspension. A
  resting executable touch consumes the setup even on a skipped or
  rejected fill. An opposing new submission suppressed by T1 also ends
  its logical setup and has a distinct terminal reason.
- At the final observed close, a volume change alone leaves an already
  resting order to the simulator's horizon handling. Record
  `no_next_bar` for an otherwise viable first arm or re-arm with a
  legal next row beyond the data. Keep typed static and retest gates,
  ineligible touches, episode links and terminal reasons. Gap flags
  include the earliest defining volume lookback and each episode's own
  observed span, including suppressed submissions.

### Execution costs and preset (D-089)

`card_costs(candles, session_dates)` builds the ×1 costs using the dates
from `build_h4` (§10 Clock map and D1/W1/H4 bars). Use a flat spread of
0.30 and slippage of 0.15 in price units, with zero commission. Mark bar i
for rollover when bar i + 1 exists and has a different session date. The
last data bar is unmarked. Short swap is zero. On a marked bar, long swap
per lot is −(0.075 × bid close[i] × contract size / 365), multiplied by
three when bar i's session date is Wednesday. Long swap is zero on other
bars. A multi-day data gap or holiday produces one rollover charge at the
observed session transition.

`card_sim_config(costs)` starts at bar zero with 10,000 in balance, a fixed
sizing balance of 10,000, 100 units per lot, and two price decimal places for
[R12 card entries](#r12-card-entries-d-117-d-120). With `stop_on_ruin=False`,
the run processes through the last bar even if balance is nonpositive.
Balance and equity metrics use fixed-risk, non-compounding sizing. The minimum
lot can raise initial money risk above the 1% target. Net R per trade is
independent of lot size because both net P&L and initial money risk scale by
lot size. The minimum and increment are both 0.01 lots, with no
maximum lot. Stops gap-fill at the open, breakeven is off and holding time
is uncapped. A single slot covers open positions and pending orders. The
simulator discards open positions at the end of the run. For ×2, pass the
base costs through `stressed_costs` (§9 Cost stress) and run the card again
with the resulting config. The new run makes its lifecycle decisions from
its own events.

### Setup lifecycle (D-086, D-091)

1. **L1.** Attribute each H-042 fill to the selected zone ID and generation
   at submission. At a merge, the new zone inherits the sum from the
   parents' active generations after processing fills on that bar. Add
   subsequent fills attributed to the new zone. A flip preserves the zone
   ID and starts a new generation with zero fills. Each zone may flip once,
   including a merged zone. A later invalidation kills the flipped zone.
   Drop a signal when the selected generation has at least three fills,
   including when an older touched zone has capacity.
2. **L2.** An H-044A pattern remains eligible until its first fill. An
   expiry or rejection leaves it available for retry while valid.
3. **L3.** An H-044B pattern remains eligible until a trade attributed to
   it closes at TP. It can re-enter after SL while valid.
4. **L4.** For H-044A and H-044B, record the first eligible pattern from the
   signal's newest-first list as the setup ID. Drop the signal if the list
   has no eligible pattern.
5. **L5.** Apply eligibility per side. When both sides survive on a bar,
   count one `both_sides` and submit zero orders.
6. **L6.** A busy submission increments `skipped_busy` only. It leaves
   the setup eligible and produces no placement, attempt or fill.

### Results

`CardRun.sim` holds the simulator result. `CardRun.trades` holds one tag
per fill, including a fill whose position is discarded. Use the simulator
submission index as the trade ID. A busy submission occupies its index.
Each tag carries the card, version `@R11`, side, setup ID, signal bar, fill
bar, ET session date and trade year. The setup ID is the H-042 zone ID or
the selected H-044 pattern ID. It is absent for H-041 and H-043. Obtain the
date from `session_dates_at` using the fill bar. Use the year of that
session date for the trade year (Y1).

`CardRun.counters` reports raw `signals`, `dropped_l1`, `dropped_l2`,
`dropped_l3`, `both_sides`, `no_next_bar`, `placed`, `skipped_busy`,
`filled`, `expired`, `rejected`, `closed_tp`, `closed_sl` and
`open_discarded`. Count outcomes from the simulator's event history and
discarded positions from its open snapshots.

## §13 Card baselines

`engine.cards.card_baseline(card, candles, root_seed=..., k=2000, workers=1)`
compares one batch-1 card with random draws from its own control pools.
Run the card at ×1 costs (§12 Card runs). Count its placed orders by
side, including placements that expire or are rejected at fill. Score the
card and each replay by mean net R across trades closed by SL or TP. The
open positions discarded at the end do not enter the score.

### Control pools

A candidate is one signal bar and side. Bar s needs a following bar,
positive range, and finite, positive Wilder ATR(14). Use the same bid
entry and stop offsets as §11 Card signals (0.02 × ATR beyond the signal
bar's high and low, with short levels mirrored). An undefined H1 state
at the anchor excludes the candidate.

- **H-041.** Read the side from H-001 after s − 2. Exclude s when s − 1 is
  the breakout bar of a congestion of at least three inside bars. Any
  signal bar colour qualifies.
- **H-042.** Use the engulfing, piercing or pin-bar predicates from §11.
  For a buy, measure from the bar's low to every active zone. For a sell,
  use the bar's high. Distance is zero within the interval and the
  gap to the nearest edge outside it. All distances must be at least one
  ATR. Active zones include broken zones and live flipped zones through
  50 bars after their latest breakout or flip, and unbroken zones through
  50 bars after they were fixed. Apply zone transitions and merges before
  testing distance. For each side use anchor s − L, with L equal to the
  median signal-to-anchor lag of the card's placed orders at ×1, rounded
  half up and floored at one bar. Report no lag and draw no controls for
  a side without placements. A flipped-zone order uses its recorded
  invalidation bar as the anchor for this calculation.
- **H-043.** For each side read the H-001 state after anchor s − L, with L
  equal to the median signal-to-anchor lag of the card's placed orders
  at ×1, rounded half up and floored at one bar. Report no lag and draw no
  controls for a side without placements. The card's anchor is the bar
  before the counter-trend run ending at s − 1. The signal body's size must
  be at most half its range. Exclude s if s − 1 is a qualifying counter-trend
  trend bar for that side. For a buy this is a bearish bar with body
  greater than half its range and range at least half its own ATR.
  A sell mirrors the colour. There is no extension requirement.
- **H-044A and H-044B.** Use three consecutive pattern bars, p1 through p3,
  with both extensions positive. Fix the limit at low(p3) for a buy.
  The anchor is p1 − 1 and its H1 state must match the side. A buy signal
  needs a bullish bar or a lower wick at least half its range. Kill the
  pattern before signal evaluation if the bar's high is strictly below
  the limit. Mirror prices and colour for sells. Include all valid patterns
  on the signal in newest-first order.
  - **A control.** Require e3 ≥ e2 and allow p3 to be the signal. Tag a
    candidate `growing` if it carries any strictly growing pattern.
  - **B control.** Require e3 ≤ e2. The pattern has no joins and its bars
    cannot signal for that pattern. Require the latest visible H4 pivot
    low for a buy and exclude the pattern if its minimum low is strictly
    below the pivot. Visibility begins at the scheduled close of the
    confirming H4 bar, including equality with the signal's H1 close.
    A missing pivot excludes the pattern. Use the mirrored comparison to
    a pivot high for a sell. Tag a candidate `shrinking` if it carries
    any strictly shrinking pattern.
  - Equal positive extensions qualify in both pools when the other
    conditions for each variant hold.

### Sampling and replay

Require a nonnegative integer root seed and a positive integer replicate
count k. Generate child seeds with `SeedSequence(root_seed).spawn(k)`.
Each replicate uses `default_rng` on its child seed. Draw without
replacement from the pools ordered by signal bar. Draw the card's placed
long count first and sort the selected long indices. Then draw and sort
the short indices using the same generator and the placed short count.
Results are ordered by child seed index for any worker count.

Replay the sampled signals through the card run layer at ×1 costs with
the same sizing, next-bar stop order, one slot for a pending order or
position, and 2R exit. H-041, H-042 and H-043 controls have no setup
lifecycle. H-044A consumes a control pattern on the first fill (L2).
H-044B consumes a control pattern after its first TP and can re-enter
after SL while valid (L3). Both select the first eligible pattern from
the newest-first list (L4). Retain the card run's side conflict and busy
handling (L5 and L6) and final-bar eligibility. Skipped draws are not
replaced.

### Inference

Let s be the card's ×1 score. A replay without an SL or TP close scores
positive infinity. Report count = number of replicate scores ≥ s,
p = (1 + count) / (k + 1), and the median from `statistics.median`.
If the card has no scored trade, report it as inconclusive with p = 1
and skip draws. If either pool is smaller than its required draw for a
scored card, flag the baseline as blocked and the card as inconclusive
with p = 1. With no draws, the replicate list is empty, the exceedance
count is zero and the median is absent.

The result carries the card, score, number of scored trades, placed
counts by side, H-042 and H-043 anchor lags, pool sizes and overlap-tagged
signal counts by side, blocked and inconclusive flags, replicate scores
and closed, placed and busy-skipped counts, exceedance count, p,
median, root seed and k.

### H-045 @R12 Baseline B

Use the arm row as the signal in each primary run and its controls. Apply
no trend filter or lag matching. Build each side's pool from armable
full-tape control plans before joint execution. Include a plan when the
observed rows from its arm through the earlier of its life end or the data
horizon intersect the ET scoring window. Order each side by (arm, shoulder
extreme row, head confirmation row). Distinct triples can have the same arm.

Draw the ×1 primary's eligible placed count on each side. Start
`SeedSequence(root_seed).spawn(2000)` independently for each ID with the
explicit root. The reproducibility root is 2026. For each child use one
`default_rng`, draw long first and short second without replacement, and
sort each side's selected indices before scheduling. Replay the bundle at
×1 and join actual placements and fills by simulator setup ID. If a side
is short, keep credited selections and draw from unused candidates on the
short sides with the same generator. Replay that whole bundle once. An
undersized pool, exhausted replenishment capacity or a second shortage
blocks the ID and preserves its completed child prefix and shortage evidence.

Use V1 windowed closed trades for the primary and replay means. Compare
supplied binary64 returns as exact rationals and count ties in the upper
tail. An adequate replay with an empty sample uses positive infinity
for the comparison.

For empty primary V1, skip draws and return zero upper-tail and replicate
counts with `blocked=false` and `inconclusive=true`. Raise a ledger error
if a scored primary V1 trade has no eligible placement. For a shortage
with nonempty primary V1, return the actual completed replicate and
upper-tail counts with `blocked=true` and `inconclusive=false`.

### H-046 @R12 Baseline B

Use the H1 ×1 primary run on the full tape. Join placements and fills by
stable simulator setup ID, including fills still open at the data end.
Credit each order once by its fill's [ET session date](#10-clock-map-and-d1w1h4-bars)
in the V1 window from [§14](#14-card-verdicts). Use the original submission
date for an order without a fill. Each credited order requests one control.

At the sell order's anchor f = c2 + 1, divide each of the following by
Wilder ATR(14) at f. The signed offset d uses zone bottom minus anchor
close, w uses the full zone width, and the signed leg size G uses the
highest high of c1−10…c1−1 minus the lowest low of c2…f. Reflect the
prices and directional comparisons for buys. The primary leg and width
gates keep their ATR witness rows from [H-046 recognition](#h-046-mid-zone-recognition-d-134).

Screen the sell pool in row order. Require twelve observed rows through s,
a later row, post-s DOWN state, finite positive ATR at s and positive
range. The difference between the twelve-row highest high and L[s] must
be at least G × ATR at s. The interval from s through the earlier of
s + 50 or the last observed row must intersect the ET window. Set the
band bottom to C[s] + d × ATR at s and then the top to bottom + w × ATR
at s. Require finite ordered bounds and top strictly below that highest
high. The shortest gap from the closed band to each closed primary zone
of either side must be at least ATR at s. Use primary zones live after s
close, including formations and excluding terminals at that close.
The ×2 audit uses the live primary zones from its own ×2 run for clearance.

For each ID, spawn children independently with `SeedSequence(2026).spawn(2000)`.
Use one NumPy `default_rng(child)` per child. Process longs first and shorts
second, each in ascending c2 order. Reserve every attempted row across both
sides within that child. Check band, clearance and finite positive raw
order geometry within 100 attempts per matched order, including the
first. Reset row availability for the next child.

Replay selected bands jointly at ×1. Apply full raw-interval D-131 formation
in (s, s−11, matched card ID) order and the D-130 execution order from
[§12](#12-card-runs). Place sells at the bottom, with stop at top +
0.05 × ATR at s and initial target L[s]. Place mirrored buys at the top.
Use [D-134](#h-046-mid-zone-run-d-134) strict raw target improvements
through the row before first touch, with the original ID and expiry and
priority reset on each replace. A close through the zone leaves the
control order resting. The order has one first return in the next 50
observed rows. Executable validity is decided at that touch.

Apply the primary credit rule to replays. A cap drop makes the replica
short. For accepted draws that lose credit, replenish once using the
lost profiles, their remaining attempts and unused rows. Preserve the
credited draws and replay the whole amended bundle. For nonempty V1, a
remaining shortage sets `blocked=true, inconclusive=false` with the actual
completed-replica and upper-tail counts from the completed prefix. With
empty V1, skip draws and return zero counts with
`blocked=false, inconclusive=true`. An eligible V1 fill with no original
placement is a ledger error.

Validate that every control replay trade has a finite return before
filtering by V1 fill date or close kind. A nonfinite return is an engine
error. Compare the primary and placement-complete replica V1 means as
exact rationals of binary64 returns. Count equality in the upper tail
and use positive infinity for a complete replica with no scored close.
Apply D-153 in [§14](#14-card-verdicts).

Baseline A, the greater-than-72-hour gap view, H4/D1/M15 and trend at fill
are deferred. The ×2 primary run supplies cost-stress evidence.

## §14 Card verdicts

`engine.cards.card_verdicts(candles, family, inputs)` evaluates one ordered
family of versioned hypothesis IDs, such as `H-041@R11`. Include superseded
versions declared in the family. Each ID supplies a ×1 card run, its
baseline result, a book-claim status, and a ×2 card run on the same H1 candles.
Raise `ValueError` for duplicate IDs in the family or inputs, missing inputs,
or inputs outside the family. The family size M includes every declared ID.
Return frozen per-card results in declaration order without reading datasets
or running cards, controls, or book checks.

### Sample and yearly stability

V2, V3 and V4 decisions use exact rational arithmetic over the supplied net R values and the baseline's exceedance count and number of completed replays, and reported values are rounded floats.

- **V1 sample.** Use the ×1 card run's SL and TP closes with the same net R
  values as the card baseline score (§13 Card baselines). Record trade count
  n, mean net R m, and sample standard deviation sd with denominator n − 1.
  The mean is absent at n = 0 and sd is absent at n < 2.
- **V2 sample rule.** An empty sample is inconclusive. A nonempty sample with
  m ≤ 0 fails. With m > 0, the result is inconclusive if n < 100 or
  n < 4 × (sd / m)². Otherwise it passes. Equality at either threshold
  satisfies that threshold. Report the required n as the greater of 100 and
  4 × (sd / m)² when both m > 0 and sd is defined.
- **V3 yearly stability.** Assign each V1 trade to the ET session year of
  its entry fill (§10 Clock map and D1/W1/H4 bars). Complete years are
  strictly between the ET session years of the first and last data bars.
  A qualifying year is complete and has at least 10 trades. A year is
  positive when its mean net R is strictly positive.
  - Check (a) is inconclusive with fewer than eight qualifying years. With
    at least eight, it fails if five times the positive qualifying year
    count is less than three times the qualifying year count. Otherwise it
    passes, including a positive share of exactly 60%.
  - Check (b) pools all V1 trades in the last three complete years, including
    years below the qualifying count. It is inconclusive with fewer than
    10 trades, fails with a mean net R of zero or below, and passes with a
    positive mean net R.
  - V3 takes the worst of (a) and (b). For each year report the trade count,
    mean, and complete, qualifying, positive and gap flags. A gap is more
    than 96 elapsed hours between consecutive data bars. Flag the ET session
    year of the later bar. Keep flagged years eligible for both checks.

### Baseline, book claim and verdict

- **V4 baseline and Holm.** Use each card's raw baseline p from §13. Set
  p used to 1 if its baseline is blocked or inconclusive, or if V2 is
  inconclusive. Sort the whole family by p used ascending, retaining
  declaration order at ties. At one-based rank i, Holm adjusted p is the
  running maximum through i of `min(1, (M − j + 1) × p_used(j))`, where j is
  the rank of each term. Reject when adjusted p ≤ 0.05. Report raw p, p used,
  rank, adjusted p and status. A card whose p was set to 1 by an inconclusive
  source is inconclusive. For other cards, rejection passes and
  nonrejection fails.
- **V5 book claim.** Accept `pass`, `fail`, `inconclusive`, `report_only` or
  `not_run` as input. Count `not_run` as inconclusive and omit `report_only`
  from the worst-of. Report the original input and its resulting status.
- **V6 card verdict.** Take the worst of V2, V3, V4 and V5 in severity order
  `fail`, `inconclusive`, `pass`. Report every contributing check at the
  verdict's severity. Carry the ×2 SL/TP trade count and mean net R as report
  fields. The ×2 fields have no effect on any status.

### @R12 verdict inputs and sample

`engine.cards.batch2_verdicts(candles, inputs)` evaluates the fixed @R12
family from supplied evidence and returns frozen verdicts in declaration
order. Supply the full execution H1 candles, ×1 and ×2 closed-trade records,
baseline tail counts, V5 outcomes, and the H-059 twin-P item. Fill indices
refer to the execution H1 candles.

- **V1 sample.** Use ×1 SL/TP closes whose entry-fill ET session date is in
  `[2005-01-01, 2026-01-01)`. Map the fill bar with
  [§10 Clock map and D1/W1/H4 bars](#10-clock-map-and-d1w1h4-bars).
  An H1 open at or after 17:00 ET belongs to the following calendar date.
  Setups and warm-up may use bars before the window. A fill in the window
  keeps its actual exit, including exits after 2025. Open-at-end positions
  are discarded. Use this sample for V1, V2, V3 and the H-059 hook.
- **H-045 placed count (D-152).** Join real placements and fills by stable
  simulator setup ID. A fill uses its own ET session date, including a
  position still open at the data horizon. A never-filled order uses its
  original submission bar's ET session date. Apply the V1 window to that
  date. An expiry, close cancel, rejected touch, resting conflict or busy
  touch can therefore credit an originally placed order. An order
  suppressed at submission has no placement. Replacements preserve one
  placement and the original submission date.
- **Trade validation.** Check every supplied ×1 and ×2 trade R before
  window or exit-kind selection. NaN or either infinity raises
  `ValueError` naming the hypothesis ID, zero-based fill bar and fill time.
  A bad trade aborts evaluation of the whole family.
- **V2 sample rule.** Apply the exact rules above to V1, using the supplied
  binary64 R values as exact rationals. Every inconclusive V2, including
  n = 0, carries reason `insufficient_data` and forces p used to 1. A
  nonempty, nonpositive-mean V2 fails and keeps its ordinary baseline p.
- **V3 yearly stability.** Check (a) uses complete years intersected with
  2005–2025. At least eight years must each contain at least ten V1 trades
  to test the positive-share rule, which passes at exactly 60%. Check (b)
  pools every V1 trade with a session year in 2023–2025, including partial
  years and years below the qualifying count. With fewer than ten pool
  trades it is inconclusive. A pool mean at or below zero fails and a
  positive mean passes. Each subcheck decides on its own data. Take the
  worse status, including a failure alongside an inconclusive subcheck.
  The existing exact arithmetic, year flags and gap rule apply.
- **×2 cost stress.** Report the count and mean R of ×2 SL/TP fills in the
  same session window. These fields have no effect on status.

### @R12 family, book claim and verdict

The declaration order is H-045@R12, H-045B@R12, H-045D@R12, H-045E@R12,
H-046@R12, H-054A@R12, H-054B@R12, H-055@R12, H-055B@R12, H-055C@R12,
H-055R@R12, H-055L@R12, H-055V@R12, H-055D1@R12, H-056@R12, H-056C@R12,
H-056V@R12, H-058@R12, H-058V@R12 and H-059@R12. Missing, duplicate or
extra IDs raise `ValueError`.

- **V4 baseline and Holm.** Use M = 20, k = 2,000 and α = 0.05.
  Validate each ID's baseline evidence before Holm. Completed replicates
  and exceedances must be nonnegative integers, with exceedances at most
  the number of completed replicates.

  - A blocked baseline accepts any such replicate count regardless of
    the inconclusive flag and forces p used to 1. A batch-2 block may
    occur after replays.
  - An unblocked, inconclusive baseline requires zero completed replicates
    and zero exceedances and forces p used to 1. In §13 the baseline is
    inconclusive when the card has no scored trade, so it skips draws.
  - An ordinary baseline, with both flags false, requires exactly 2,000
    completed replicates.

  Invalid baseline evidence raises `ValueError` naming the hypothesis ID,
  both flags and the replicate count. The whole family evaluation aborts
  with no partial result. Compute raw p as the exact fraction
  (1 + exceedances) / (1 + completed replicates), with denominator
  (1 + 2,000) for an ordinary baseline. Use raw p unless a baseline rule
  or an inconclusive V2 forces p used to 1. Apply the Holm rule above to all
  20 IDs, with declaration order at ties and rejection at adjusted p ≤ 0.05.
- **V5 book claim.** Supply a nonempty ordered tuple of parts with status
  `pass`, `fail`, `inconclusive` or `report_only`, or supply the whole-claim
  status `not_run` or `not_applicable`. Keep all parts and their evidence.
  Among deciding parts take the worst status. A claim with all
  `report_only` parts is `report_only`. A `not_run` claim is inconclusive.
  H-045B@R12, H-055C@R12, H-055R@R12 and H-056C@R12 require
  `not_applicable`. Every other ID rejects that status with `ValueError`.
- **H-059 twin-P item.** H-059@R12 supplies the status of “mean net R
  strictly above twin P” with optional evidence. Accept `pass`, `fail`,
  `inconclusive` or `not_run`. The item is inconclusive when supplied as
  `not_run` or when V2 is inconclusive. Supplying it for any other ID
  raises `ValueError`. The verdict evaluates the supplied status.
- **V6 card verdict.** Take the worst status of V2–V5 and the H-059 item
  where applicable, in severity order `fail`, `inconclusive`, `pass`.
  Exclude `report_only` and `not_applicable` V5 checks. Report every check at
  the verdict's severity, including ties. A V3 or V5 failure decides the
  verdict even when V2 is inconclusive.

## §15 Book-claim checks

`engine.cards.card_book_claim(card, candles, root_seed=...)` evaluates one
batch-1 book claim on the full chronological H1 bid file. It returns a frozen
result with the card and control populations, one-sided z and p, and the
book-claim status for §14 Card verdicts. Each population reports buy and sell
cases, successes, S5 counts, exclusions past the last bar, and shares.
Pool both sides by summing counts before dividing. An empty population has
no share. H-042 control also reports dropped draws and draws without a touch.
H-043 splits its card counts by the `full_reversal` tag.

Each pooled population needs at least 30 cases. Below that threshold the
status is `inconclusive`. Otherwise it is `pass` when
`x_card × n_control > x_control × n_card`, with x the number of successes
and n the number of cases. Equality and a smaller card share yield `fail`.
Use integer products for the comparison. Count S5, where both levels
are first reached on the same bar, in the denominator and separately from
successes. Exclude and count observations whose fixed window extends past
the last bar, even when a terminal outcome is visible within the file.

For reporting, use the pooled two-proportion z statistic. With pooled
success fraction q = (x_card + x_control) / (n_card + n_control), compute
z = (card share − control share) / sqrt(q × (1 − q) × (1/n_card + 1/n_control)).
The one-sided p is 1 − Φ(z), computed as erfc(z / sqrt(2)) / 2. Omit z and p
when either population is empty or q is 0 or 1. Neither statistic affects
the status.

### H-041 Failed congestion breakout

The card population contains each 41a breakout bar s from §11 Card signals.
The control population contains every other bar whose close is strictly
outside the preceding bar's range. Use the existing inside-bar definition,
including closes at the prior range edges. A downside breakout succeeds
when close(s+1) > open(s+1). An upside breakout succeeds when
close(s+1) < open(s+1). Use the breakout direction regardless of the breakout
bar's colour. A doji at s+1 is a failure. Apply no trend filter.

### H-042 Congestion zone retest

Use the zone generations and 42a breakouts from §11 Card signals. For a buy
with breakout at k, take the first bar t with low(t) ≤ top during
k+1 through k+50, inclusive. A merge is a new generation with a fresh
breakout. Exclude flipped zones. A generation with a complete life and
no touch contributes no case. Count one exclusion when k+50 is past the
last bar, or when there is a touch but t+2 is past the last bar. Scan t
through t+2 in order. A bar with high < bottom ends the scan as a failure,
and a bar with close > top ends it as a success. With neither condition
the case fails. Sell checks mirror the prices and inequalities.

For each card case draw ten control bands. Sort cases by k, with buys first
at equal k. Spawn one child of `SeedSequence(root_seed)` per case in that
order. Each child's generator supplies its ten draws in sequence. Use
Wilder ATR(14) and the card band's normalized width
w = (top − bottom) / ATR(k) and offset d = (close(k) − top) / ATR(k).
A case without a finite, positive breakout ATR retains its card outcome
and contributes ten dropped control draws.

Each try samples b uniformly from the bar indices with b+50 at or before
the last bar. Require finite, positive ATR(b) and the same H-001 H1 state
after b as after k, including undefined. Set top_c = close(b) − d × ATR(b)
and bottom_c = top_c − w × ATR(b). Require low(b) > top_c. The gap from the
band [bottom_c, top_c] to every active zone must be at least ATR(b).
Overlapping intervals have zero gap. Use the active-zone definition in
§13 Card baselines after zone transitions and merges at b. Mirror for
sells. Try at most 100 times per draw. Count a draw with no accepted band
as dropped. For an accepted band, apply the card's first-touch and outcome
rules to b+1 through b+50, counting no-touch and past-end draws separately.
Pool the completed cases across all draws.

### H-043 Failed counter-trend bars

Use every detected H-043 failure bar s from §11 Card signals before busy or
setup lifecycle filters. For controls use the H-043 pool in §13 Card
baselines, with H-001 read after s − L. Compute L per side with the same
lag helper on the card's ×1 placed orders. Scan s+1 through s+5. For buys,
high > high(s) first is a success, and low < low(s) first is a failure.
Mirror for sells. Same-bar first hits are S5 and no hit is a failure.

### H-044A Shrinking pullbacks

Evaluate every valid three-bar pattern from §11 Card signals and every
control-A pattern from §13 Card baselines, including overlaps. Both
require positive extensions e2 and e3 and the matching H-001 state after
the bar before p1. The card requires e3 < e2 and the control requires
e3 ≥ e2. Apply only the extension and anchor conditions. Scan p3+1 through
p3+10. For buys, high > high(p1) first is a success and low < low(p3)
first is a failure. Mirror for sells. Same-bar first hits are S5 and no
hit is a failure.

### H-044B Growing pullbacks

Return `report_only` without evaluating candles.

### H-045 @R12 Quasimodo

Run the physical base twice at ×1 on the full tape for the common strong
and weak MPL cohorts. Each uses the selected first pair with valid width,
its actual follow-through close and the base geometry, readiness and
lifecycle. Unknown width or follow-through supplies no case.
Run the full cluster-free base at QML independently, with the base head
stop, fixed target and D-131 point lifecycle.

Use actual fills with entry dates in the V1 window, including eligible
open snapshots. Measure a symmetric target on the D-130 grid from the
rounded fill and original executable stop. Scan 200 observed rows starting
on the fill row, and use the executable bid for long exits and ask for
short exits. Include later years where the tape supplies the rows. Exclude
an incomplete window before testing touches. At the first touch, assign a
simultaneous stop and target to S5 and to the adverse outcome. A window
with neither touch is a case with no success. Record the horizon exclusion
count and case denominator for each side of every population.

For C, D and E the deciding parts are strong versus weak and strong versus
cluster-free base, in that order. Pool the two sides and require at least
30 cases in each group of a comparison. Compare shares by integer
cross-products with strict greater-than. Equality fails. C appends C
versus the strong base and D appends D versus C as `report_only` parts
using the same race and floor with their actual ×1 populations. Carry
the per-side sizes of both groups and the descriptive comparison status
(`pass`, `fail` or `inconclusive`) alongside each part's populations.

B's V5 is `not_applicable`. Its companion raw hold comparison uses the
same strong MPL and QM prerequisites for both cohorts. The single-break
group requires the clean completion close. The multi-bar group requires
an initial through-F wick b with open above F and close at or above F,
followed by the first later close s below F within the original life.
Set s = b for the single break. At readiness r = max(k, f, s), require
r < b + 50, valid pre-arm structure and no raw F return on s < i ≤ r.
Cancel on a close beyond the physical far edge at readiness and on every
waiting close before the return. Take the first raw return to F on
r < u ≤ b + 50, with touch before a same-row close cancel. Use u's ET
date and require the full three observed rows u…u+2. A close strictly
below F on any of these rows is a sell hold. Count one independent raw
case per qualifying triple. Mirror buys, pool both sides, and use the
same case floor and strict comparison.

Keep Baseline A, the gap-excluded view and timeframe sensitivities
report-only and outside the binding Baseline B and V5 checks. Use the full
data horizon for the primary and control runs. Derive the gap-excluded
view from the same run and show both denominators. Flag gaps longer than
72 elapsed hours from the earliest row used by the setup through its exit.

### H-046 @R12 mid-zone

Form strong and known-weak cohorts separately on full H1. Apply the same
pair, leg, width and physical zone rules as the primary. Require the
observed follow row and positive ATR there, and record its post-close
H-001 state. Use that state for grouping. Apply D-131 from [§12](#12-card-runs)
to each cohort using the raw physical bands. Each admitted zone gets its
own first executable return in the next 50 rows. Use the D-134 stop and
target through the bar before touch and check D-130 executable validity at
the touch. A rejected touch consumes that return. Each valid fill is
independent of other positions.

Use fills with an [ET session date](#10-clock-map-and-d1w1h4-bars) in the
[D-153](#14-card-verdicts) window. Require all 200 observed rows j…j+199
from the fill. Count and exclude truncated windows before looking for a
hit. Use the rounded fill and original rounded stop to set an equal
target distance in D-130 cent ticks. Scan from the fill row using
executable bid for long exits and ask for short exits. Equality touches.
The stop wins a same-row first double touch, which is counted as S5. A
case with neither touch through the last row contributes to the denominator.

Compare with-trend and counter-trend fills from the strong cohort in the
first deciding part. Compare with-trend strong and with-trend weak fills
in the second. Track undefined trend outside both comparisons. Pool counts
across directions. Each deciding part requires at least 30 complete cases
per pooled group and compares favorable-first point estimates by strict
integer cross-products. Ties fail when both groups meet the floor. Store
counts by side and group as evidence, including S5 and data-end exclusions.
Use no additional statistic. The book's 85% is descriptive. Combine the
parts using the D-153 worst-of rule.

## §16 Validation report

`engine.cards.assemble_validation_report(inputs, verdicts, provenance)`
assembles a frozen report from completed results keyed by versioned
hypothesis ID. Supply the ×1 and ×2 card runs (§12 Card runs), the ×1
baseline (§13 Card baselines), the book-claim result (§15 Book-claim
checks), and the verdicts in declared family order (§14 Card verdicts).
The assembler reads no datasets and performs no evaluations.

Provenance records the dataset SHA-256, row count, first and last raw
bar timestamps, Git HEAD SHA, installed engine version, Python and NumPy
versions, ordered family with M and card version tags, rules package,
root seed, k, D-089 ×1 cost parameters and the ×2 factor (§9 Cost stress).
The assembler requires ×1 slippage to be a finite real scalar in price units.
Every card records all V1–V6 fields, including the yearly rows and gap
flags, both runs' counters, the ×2 count and mean R, all baseline fields
and its ordered replicate records, and the book-claim populations
including pooled counts and shares.

Report the declared family and any superseded versions. Report required
draw and available pool counts as integers for each side and identify
the ET years carrying a gap flag from §14. When the ×1 spread and
slippage are constant across all bars, include a note with both values.
Include the batch's declared disclosures. For batch 1, these cover the
H-043 anchor correction after an engineering run (D-098, D-100), the
provisional H1 label clock (D-083), and the unavailable M15 checks (D-085).

The JSON renderer sorts keys and preserves round-trip float values using
Python's float representation. Encode positive infinity as the string
`"+inf"` and raise `ValueError` naming the field for NaN or negative
infinity. Both formats use UTF-8, LF and a trailing newline. Markdown
displays R and p with four decimals using Python format. Its single
plain-language verdict sentence per card reads “Edge beats its own random
baseline after Holm correction, with enough trades and stable years.”
for a pass, “No demonstrated edge:” followed by the deciding checks
for a fail, and “Not enough evidence either way:” followed by the
deciding checks for an inconclusive verdict. Markdown is never used as
input to calculations.

Run the batch from a clean checkout with
`uv run --locked --managed-python python -m engine.cards.batch1 --data-dir <dir> --out-dir <dir> [--k N]`.
The runner verifies Git status and HEAD and loads the registered
`XAU_1h_data.csv` from the supplied data directory. Batch 1 declares
H-041@R11, H-042@R11, H-043@R11, H-044A@R11, and H-044B@R11 in that order
with M = 5 and no superseded versions. Its rules package is R12a. Each
baseline and book claim uses root seed 2026, and k defaults to 2000.
The runner uses `card_costs` and `card_sim_config` at ×1 and applies
`stressed_costs` at ×2. It writes `batch1-report.json`,
`batch1-report.md` and `batch1-runlog.json` in the supplied output
directory. The reports contain no wall-clock or timing values, so
identical inputs produce identical report bytes. Elapsed time appears
only in the run log.

### @R12 verdict renderers

`engine.cards.render_batch2_json(verdicts)` and
`engine.cards.render_batch2_markdown(verdicts)` serialize the @R12 verdicts
in supplied order. Both use UTF-8, LF and a trailing newline. JSON uses
sorted keys and round-trip floats. Markdown shows R and p with four decimals.

Whenever V2 is inconclusive, its Markdown line uses the exact label
“inconclusive — insufficient data” and the JSON sample has the reason
`insufficient_data`. Include that label in the Markdown verdict sentence
and carry the reason at card level in JSON when V2 is among the deciding
checks. Ties count. A V3 or V5 failure leaves the V2 label and sample reason
in place and decides the sentence on the failing checks. A JSON reason is
`null` where it does not apply.

## §17 Position-based screening

### 17.1 Scope and §1 mapping

`engine.screening` provides the Dukascopy M1 adapter, ET17 D1 clock,
holdout access boundary, monthly rules R1–R3, screening ledger, and
score, null and family inference for position-based screening (D-168, D-171),
with a runner for extraction, evaluation and reporting (§17.14).
The package keeps computation pure and confines I/O to entry points.
It imports no project-internal code outside engine, adds no dependency
and writes no cache. See [Dependency rules](ARCHITECTURE.md#dependency-rules).
For screening, D-168 and D-171 replace §1's R-multiple with fixed risk,
SL/TP and random-entry baseline invariants. The §1 requirements for closed-bar
inputs, next-bar execution, costs always on and determinism still apply.

### 17.2 M1 source and pairing

The input files are
`<data_dir>/dukascopy/<instrument>/<instrument>-m1-<bid|ask>-2005-2025.csv`.
The CSV columns in order are `timestamp,open,high,low,close,volume`. The
timestamp is a UTC epoch millisecond in `[946684800000, 4102444800000)`
(2000-01-01Z through the exclusive 2100-01-01Z), divisible by 60,000.
Each row closes 60,000 ms after its open. Direct bid timestamps for the D1
clock must have type `int` exactly. The clock raises `ValueError` for `int`
subclasses, `bool`, `float` and timestamps outside the feed domain. It filters
the requested range in integer milliseconds before converting row timestamps
to ET session keys.

Prices are positive integer ticks on the feed's exact grid. EURUSD, GBPUSD,
AUDUSD, NZDUSD, USDCAD and USDCHF have five price digits. XAUUSD, XAGUSD,
USDJPY, DEUIDXEUR and BRENTCMDUSD have three. Volume is an exact nonnegative
fraction. Numeric fields use plain decimal notation. Empty fields, booleans,
nonfinite values, exponents, off-grid prices and duplicate or decreasing
timestamps are errors. Before exact conversion, strip leading integer zeros except
one, trailing fractional zeros and a decimal point with no remaining
fractional digits. The normalized field may contain at most 64 characters.
A zero inserted for computation in a fraction-only field does not count
toward the limit.
A price with more remaining fractional digits than the grid allows is
off-grid. A high below either open or close or a low above either open
or close is also an error. The CSV reader raises `ValueError` for invalid
content, invalid values and failed validation. The message names the file
and, for row errors, the one-based data row number. Operating-system I/O
errors, including missing files, permission failures and read errors,
propagate unchanged as `OSError` subclasses. Missing minutes remain gaps.

Pairing keeps the original bid and ask observations and joins their minute
opens by equal timestamps. An unmatched minute is one-sided and invalid.
Open and close flags are independent. A crossed quote (bid above ask) is
invalid. A zero spread is valid and flagged separately from a positive spread.

### 17.3 ET17 D1 bars and eligibility

The ET zone is `America/New_York`. A minute open before 17:00 ET takes
that calendar date as its key. An open at or after 17:00 ET takes the
next date. The bin for key D is the half-open interval from 17:00 ET
on D−1 through 17:00 ET on D, represented in UTC epoch ms. Monday
through Friday are session keys.

The frozen schedule version is `et17-sched-v1`. A minute is scheduled
when its open lands in the applicable half-open local window.

| Instruments | Zone | Schedule |
| --- | --- | --- |
| EURUSD, GBPUSD, USDJPY, AUDUSD, NZDUSD, USDCAD, USDCHF | `America/New_York` | Sunday 17:00 to Friday 17:00 |
| XAUUSD, XAGUSD | `America/New_York` | Sunday 17:00 to Friday 17:00, excluding 17:00 to 18:00 each day |
| DEUIDXEUR | `Europe/Berlin` | Monday to Friday, 01:00 to 22:00 each day |
| BRENTCMDUSD | `Europe/London` | Monday to Friday, 01:00 to 23:00 each day |

Holidays stay on the schedule. For each weekday bin, N counts scheduled
minute opens by stepping through UTC minutes and evaluating each in its
schedule zone. N = 0 denotes a non-session. A weekday-bin bid row outside
the schedule is tagged `outside_schedule`, counted for that bin and
excluded from the bar and n. A scheduled bid minute with a Saturday or
Sunday key is tagged `weekend_key` and counted without entering a D1 bar.

For a session, n counts the unique scheduled bid minutes present. D1
open is the first open, high is the highest high, low is the lowest low,
close is the last close and volume is the exact sum. The bar is eligible
if N > 0 and `10*n >= 9*N`. If n = 0, OHLC is absent. The bar becomes
final at the scheduled ET17 close and uses only minutes whose close is
at or before it.

The last weekday key with N > 0 in an ET calendar month is its scheduled
month-end. The schedule fixes that key before observations are considered.
An ineligible or missing month-end is unusable. The calendar exposes
zero-based ordinals across scheduled sessions in the requested range,
including sessions with missing or ineligible bars.

### 17.4 Holdout lock and IS extract

The holdout covers ET keys 2022-01-01 through 2025-12-31. Its half-open
UTC minute-open range is `[1640988000000, 1767218400000)`. In-sample (IS)
owns earlier opens, including `1640987940000`, the minute that closes at
the cut. Opens at or after `1767218400000` belong to neither split. In IS
mode a bin straddling the cut raises an error.

The IS reader streams the source and stops after checking the timestamp
of the first row at or after the cut. Its price and volume fields and
later rows are never parsed. The IS extractor requires the manifest basename
`MANIFEST.sha256` for each of the original eight instruments and
`MANIFEST-fx3.sha256` for NZDUSD, USDCAD and USDCHF. Before opening or hashing
any file, it raises `ValueError` on a mismatch and names the instrument and
both the supplied and expected basenames.

For `MANIFEST-fx3.sha256`, it checks the entire manifest before hashing the
source, using the existing source-manifest line format, which accepts uppercase
hexadecimal digests and CRLF. The manifest must contain exactly one entry for
each of the six relative paths `<ins>/<ins>-m1-<bid|ask>-2005-2025.csv` for
`nzdusd`, `usdcad` and `usdchf`. Missing, duplicate (regardless of digest) and
extra entries, including other-directory, `../`, absolute and v1 paths, raise
`ValueError` naming the manifest and the offending path. `MANIFEST.sha256`
continues to use the existing reader.

The extractor hashes the entire source as opaque bytes and checks its SHA256
against the selected digest before parsing the header or rows. It writes the
exact source byte prefix (header and rows with opens before the cut) to the
caller-provided output and returns its SHA256. Invalid content raises
`ValueError`, `OSError` propagates unchanged, and errors leave no new output.

`open_holdout` first verifies an owner-written JSON record at
`<data_dir>/locks/holdout-unlock-v1.json` by default. The record must be a
regular file and its final path component cannot be a symlink. Its
device and inode must differ as a pair from the source file's. Verification
stats the source before opening the record with `O_NOFOLLOW | O_NONBLOCK`.
It checks the opened descriptor with `fstat` and stats the source again.
If the source identity changes or the descriptor matches either source
identity, verification raises `ValueError` and closes the descriptor
without reading it. A symlink detected by the pre-open regular-file check
also raises `ValueError`. If the second source stat fails, its `OSError`
propagates unchanged. `ELOOP` from the guarded record open also propagates
unchanged. Verification reads only from the checked descriptor and closes
every opened record descriptor on success or failure. The record size limit
is 65,536 bytes, with a bounded read of 65,537 bytes to detect an oversized
record.

The record has exactly two keys, `payload` and `payload_sha256`. The
digest has 64 hexadecimal characters. Verification accepts lowercase and
uppercase hex digits. The hash covers the exact canonical payload bytes,
encoded as UTF-8 with sorted object keys and separators `(",", ":")`.
Non-ASCII characters are literal UTF-8 bytes. Floating-point and nonfinite
JSON values are invalid. The payload has exactly these fields.

| Field | Value |
| --- | --- |
| `schema` | `edgeproof-holdout-unlock-v1` |
| `manifest_id`, `manifest_sha256` | Expected manifest identifier and SHA256 |
| `holdout_start_ms`, `holdout_end_ms` | Integer UTC epoch ms bounds above |
| `config_sha256`, `family_id`, `ledger_head` | Expected configuration SHA256, family identifier and ledger head |
| `source_sha256`, `is_extract_sha256` | Objects mapping basenames to hex SHA256 digests |
| `issued_at_utc` | Expected ISO 8601 UTC timestamp ending in `Z` |

Every digest map key, including in caller expectations, must be nonempty,
cannot be `.` or `..`, and cannot contain `/`, `\` or NUL.
Verification matches every field against caller-supplied expectations.
The approval record and holdout readers raise `ValueError` for invalid
content, invalid values and failed validation. The message names the file
and, for CSV row errors, the one-based data row number. Operating-system I/O
errors, including missing files, permission failures and read errors,
propagate unchanged as `OSError` subclasses.

Without a verified owner record, engine code does not access source data
through `open_holdout` or parse or yield any locked-period price or volume.
The IS reader's cut-row timestamp check and the IS extractor's opaque
whole-file hashing are the permitted pre-approval reads described above.
A record descriptor that turns out to refer to a source is closed without
reading it. The owner is the only data-directory writer. Source changes by
that writer after verification succeeds are outside the threat model.
After authorization, the reader checks the entire source against the
SHA256 digest for its basename before parsing any holdout row. It yields
validated rows inside the holdout range. Verification writes no files.

### 17.5 Execution

The caller supplies paired M1 observations, a half-open quote range and
decisions in strictly increasing UTC time. Split start and end must both be
Monday–Friday ET17 instants. Minute labels increase strictly, use the
feed's minute grid and must be earlier than split end. Each present side
of an injected pair must have the same timestamp as the pair label.
Quotes before split start do not enter execution or marks. Invalid
bounds, mismatched labels and quotes at or after split end raise
`ValueError`. Execution and accounting do not open feed files.

The split starts flat with zero cash. Holdings and targets are integer thirds
from −3 through +3 of one native unit. Booleans are invalid. A decision time
T must be a Monday–Friday ET17 instant from split start through split end.
At T, the order delta is target minus current holding. A zero delta is
logged as no order. A flip
executes the full delta in a single order. A new decision cancels any still
pending order as superseded. Under the weekday ET17 rule, the prior order
reaches its expiry by the next eligible decision time, and expiry at that
instant precedes the new decision.

The deadline D is the next Monday–Friday ET17 instant after T. Execute at
the first scheduled open with label t in `[T, D)` and before split end
whose bid and ask opens are both present, positive, on grid and uncrossed.
Buys pay the ask and sells receive the bid. A zero spread is fillable and
flagged. A fill records T, t, side, signed delta, bid, ask, price, the zero
spread flag and the wait `t − T` in milliseconds. With no valid open the
order expires at D with reason `expired` and the holding unchanged,
including when D equals split end. A decision at split end has no fill
window. Log a nonzero delta with reason `split_end`, or record no order
for a zero delta.

Feed prices convert exactly as `Fraction(ticks, 10**feed_digits)` using
the digits in §17.2. A fill changes cash by `−(delta_thirds / 3) × price`.
Cash, marks, NAV and swap are exact fractions in native profit currency.
The engine performs no float conversion or rounding.

### 17.6 Marks and checkpoints

Checkpoints occur at every Monday–Friday ET17 instant C in `(start, end]`.
The split starts with no mark. At each checkpoint apply these phases in order.

1. Close minutes whose label plus 60,000 ms is at or before C.
2. Mark at the midpoint of the latest scheduled minute whose closing bid
   and ask are both present, positive, on grid and uncrossed. A carried
   mark is stale when its close time is at or before the prior checkpoint.
   Report mark age `stale_ms = C − close_time` when a mark exists.
3. Accrue swap on the holding after all fills with labels earlier than C.
4. Record NAV as cash plus `(holding_thirds / 3) × mark`. A flat holding's
   NAV is its cash even if no mark exists.
5. Resolve any order whose deadline is C. At split end, log any decision
   at C without a fill and seal the book.
6. At an earlier checkpoint, evaluate the decision at C, if supplied. A
   fill labelled C belongs to the following interval.

A held checkpoint with no mark ever has unavailable NAV and is inconclusive.
A held terminal book is inconclusive unless a valid paired close occurred
after the previous checkpoint and at or before split end. Use split start
as the first interval's lower bound.

### 17.7 Swap

Every Monday–Friday ET17 checkpoint applies the broker ratio for that ET
weekday, including holidays and sessions with missing quotes. For a nonzero
holding, use the signed long rate for a positive holding and the signed
short rate for a negative holding. Add
`rate × factor × weekday_ratio × abs(holding_thirds / 3)` to cash. The
factor is point for `SYMBOL_SWAP_MODE_POINTS` and inverse contract size
for `SYMBOL_SWAP_MODE_CURRENCY_SYMBOL`. The result is per native profit
currency, with no currency conversion.

The swap loader takes an injected PU Prime snapshot path. It verifies
SHA256 `4830850bc0eabf4ebec87edd3834e6b2c1832dea89fc30ffe5d19e06a2c15fe1`
before parsing the ISO-8859-1, CRLF TSV. Six metadata rows precede the header
and 1,484 symbol records. The loader selects the eleven feed-to-broker mappings
and returns frozen per-instrument specs.

| Feed | Broker |
| --- | --- |
| XAUUSD | XAUUSD.s |
| XAGUSD | XAGUSD.s |
| EURUSD | EURUSD.s |
| GBPUSD | GBPUSD.s |
| USDJPY | USDJPY.s |
| AUDUSD | AUDUSD.s |
| DEUIDXEUR | GER40.s |
| BRENTCMDUSD | UKOUSD.s |
| NZDUSD | NZDUSD.s |
| USDCAD | USDCAD.s |
| USDCHF | USDCHF.s |

The pinned broker rows are listed below. Read ratios in Sun–Sat order
from `swap_sun`, `swap_mon`, `swap_tue`, `swap_wed`, `swap_thu`,
`swap_fri` and `swap_sat`.

| Symbol | Mode | Long | Short | Triple day | Contract | Point | Ratios Sun–Sat | Base/profit |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| XAUUSD.s | POINTS | −66.91 | 29.44 | WED | 100 | 0.01 | 0,1,1,3,1,1,0 | XAU/USD |
| XAGUSD.s | POINTS | −5.40 | 3.38 | WED | 5000 | 0.001 | 0,1,1,3,1,1,0 | XAG/USD |
| EURUSD.s | POINTS | −5.91 | 1.59 | WED | 100000 | 0.00001 | 0,1,1,3,1,1,0 | EUR/USD |
| GBPUSD.s | POINTS | −3.65 | −3.64 | WED | 100000 | 0.00001 | 0,1,1,3,1,1,0 | GBP/USD |
| USDJPY.s | POINTS | 6.73 | −21.38 | WED | 100000 | 0.001 | 0,1,1,3,1,1,0 | USD/JPY |
| AUDUSD.s | POINTS | 0.49 | −1.94 | WED | 100000 | 0.00001 | 0,1,1,3,1,1,0 | AUD/USD |
| GER40.s | CURRENCY_SYMBOL | −4.0107 | 0.4266 | FRI | 1 | 0.01 | 0,1,1,1,1,3,0 | EUR/EUR |
| UKOUSD.s | POINTS | 55.8963 | −112.6407 | FRI | 1000 | 0.001 | 0,1,1,1,1,3,0 | USD/USD |
| NZDUSD.s | POINTS | −3.40 | 1.27 | WED | 100000 | 0.00001 | 0,1,1,3,1,1,0 | NZD/USD |
| USDCAD.s | POINTS | 2.38 | −8.02 | WED | 100000 | 0.00001 | 0,1,1,3,1,1,0 | USD/CAD |
| USDCHF.s | POINTS | 6.17 | −13.86 | WED | 100000 | 0.00001 | 0,1,1,3,1,1,0 | USD/CHF |

Each selected mode must be one of the two modes above. Rates, point and
contract size parse from plain decimal strings to exact fractions. Point
and contract size must be positive. Each of the seven ratios must be 0, 1
or 3. Invalid content or values raise `ValueError`. Operating-system I/O
errors propagate unchanged.

### 17.8 Cost stress

Compute x1 and x2 in one pass with shared decisions, fill labels, expiries
and marks. At x2 keep the mid fixed and double the half-spread. A buy pays
`ask + (ask − bid) / 2` and a sell receives `bid − (ask − bid) / 2`.
A nonpositive stressed fill price makes x2 inconclusive. Its cash and NAV
stay unavailable through split end, even if a later fill flattens the
holding. x1 continues to value cash and NAV normally. Double negative
swap amounts and apply nonnegative swap amounts at x1. Each scenario
reports its own status and any reasons for an inconclusive result.

### 17.9 Rules R1–R3

The caller binds closed ET17 D1 bars to the instrument by building the bars
from that instrument's own bid source. The D1 bar type carries no instrument
identifier. The caller supplies the instrument's scheduled calendar through
an inclusive last key. The rules recompute it with `session_calendar` from
January 1 of the permitted start year through that last key. The last key
must be an exact `date`. For calendar sessions and D1 bar sessions, the
rules require an exact `ScheduledSession` with an exact `SessionBin`
interval before checking their fields. Session keys must be exact `date`
values. UTC bounds, scheduled minute counts and session ordinals must be
exact `int` values. Month-end flags must be exact `bool` values. Invalid
structure or field types raise `ValueError`. Calendar sessions must match
the recomputed schedule.
Bar sessions must match it by key, UTC bounds, scheduled minute count and
month-end flag. Bars can have a different ordinal because their builder
can start at a different key. The rules use the recomputed sessions after
validation. A mismatch, a bar key outside the calendar, a duplicate or
non-increasing bar key, or an eligible bar without an integer close raises
`ValueError`. Rules perform no file I/O.

| Instruments | Permitted start year |
| --- | ---: |
| EURUSD, GBPUSD, USDJPY, AUDUSD, NZDUSD, USDCAD, USDCHF | 2005 |
| XAUUSD | 2006 |
| XAGUSD | 2008 |
| DEUIDXEUR | 2014 |
| BRENTCMDUSD | 2018 |

Family v1 (§17.10 and §17.14) uses only the original eight instruments.

The rules use the validated `Split` bounds of §17.5. A candidate is each
scheduled month-end whose ET17 close T is within `start <= T <= end`.
Use only bars final at or before T. The bar final at T is available to the
decision at T. If that bar is missing or ineligible, record
`skipped_month_end` and hold. If it is eligible but any required endpoint
precedes the calendar or has a missing or ineligible bar, record
`undefined_lookback` and hold. Session lookbacks count scheduled ordinals
even when intervening observations are missing. Month-end lookbacks count
consecutive scheduled month-ends.

Let `C_i` be the current bid close in exact integer ticks and `i` its
scheduled ordinal. A positive, negative or zero difference has sign 1, −1
or 0 respectively. Targets are in thirds of a native unit.

| Rule | Required endpoints | Target thirds |
| --- | --- | --- |
| R1 | Ordinal `i - 252` | `3 * sign(C_i - C_{i-252})` |
| R2 | Ordinals `i - 21`, `i - 63`, `i - 252` | Sum the three signs `sign(C_i - C_{i-k})` for those lags |
| R3 | The current and previous nine scheduled month-ends | 3 if `10 * C_i` strictly exceeds the sum of the ten closes, otherwise 0 |

Return one frozen record per candidate in time order. It includes the slot
ID, month-end date key, T in UTC epoch milliseconds, status, endpoint date
keys, component signs and target thirds or `None`. R1 and R2 report endpoint
keys in lag order and R3 reports them from oldest through current. An
endpoint before the calendar has key `None`. Component signs are present
for decided R1 and R2 records. Each `decided` record also emits a
`Decision(timestamp_ms, target_thirds)` in strictly increasing order. The
execution and accounting rules of §17.5 and §17.6 handle zero deltas and
decisions at split end.

### 17.10 Ledger

The family ID is `edgeproof-screen-family-v1`. A single manifest reserves
all 39 slots in declaration order. Slot IDs have the form `<rule>.<feed id>`.
The `family_reserved` payload has one key, `slots`, with this ordered list.

| Rule | Status | Feed IDs in order |
| --- | --- | --- |
| R1 | `defined` | xauusd, xagusd, eurusd, gbpusd, usdjpy, audusd, deuidxeur, brentcmdusd |
| R2 | `defined` | xauusd, xagusd, eurusd, gbpusd, usdjpy, audusd, deuidxeur, brentcmdusd |
| R3 | `defined` | deuidxeur, xauusd, xagusd, brentcmdusd |
| R5 | `declared` | usa500idxusd, usatechidxusd, deuidxeur |
| R6 | `declared` | usa500idxusd, usatechidxusd |
| R4 | `pending` | xauusd, xagusd, eurusd, gbpusd, usdjpy, audusd, deuidxeur, brentcmdusd |
| R7 | `pending` | eurusd, gbpusd, usdjpy, audusd |
| R8 | `pending` | brentcmdusd, usa500idxusd |

Every slot object has `slot_id` and `status`. For a defined slot it also has
`definition` and its lowercase `sha256`. Each initial definition has
`schema` set to `edgeproof-rule-def-v1`, `rule`, `instrument` (the feed ID),
`params`, `schedule_version` set to `et17-sched-v1` and `first_key` in
`YYYY-MM-DD` format. The parameter object contains `lookback_sessions`
equal to `[252]` for R1 or `[21,63,252]` for R2, or `month_ends` equal to
10 for R3. The digest covers the canonical definition bytes.

The caller injects the ledger path and a clock for record UTC timestamps.
Each record is one canonical JSON object as in §17.4, with ASCII object
keys and a single terminating LF. The record has exactly these keys.

| Field | Value |
| --- | --- |
| `schema` | `edgeproof-ledger-v1` |
| `seq` | Integer starting at 0 and incrementing by 1 per stored record |
| `event` | `family_reserved`, `slot_defined` or `outcome` |
| `utc` | Injected UTC time as `YYYY-MM-DDTHH:MM:SSZ` |
| `family_id` | `edgeproof-screen-family-v1` |
| `slot_id` | Reserved slot ID or `null` |
| `fingerprint` | Opaque 64-character lowercase hexadecimal digest or `null` |
| `prev_hash` | 64 zeros at sequence 0, otherwise the previous record hash |
| `payload` | Event-specific object |
| `record_hash` | Lowercase SHA256 of the canonical record bytes with this key omitted |

The latest `record_hash` is the ledger head. An empty ledger has no head.
The first event must be `family_reserved` with both `slot_id` and
`fingerprint` null. It occurs exactly once. A `slot_defined` event defines
a declared or pending slot once, with a null fingerprint and a payload
of `definition` and its canonical `sha256`. An `outcome` requires a defined
slot, a fingerprint and an object payload. Each defined slot can record one
outcome. Retrying the same slot definition with identical definition and
digest, or the same outcome with identical fingerprint and payload,
returns the original record without a write. A conflicting retry or a
second reservation raises `ValueError`. This includes an identical second
reservation in family v2.

Append and verification open the file with `O_NOFOLLOW`. A symlink in the
final path component raises `OSError` in both cases. Append takes a private
payload snapshot by decoding its canonical bytes. Validation, hashing and
writing use that snapshot. Append opens the file relative to the opened
parent directory with `O_RDWR | O_APPEND | O_CREAT | O_NOFOLLOW` and mode
`0o644`. Append acquires an exclusive `flock` on
the file descriptor and verifies the entire file under the lock. It
writes one complete record in a single write and treats a short write
as an error. Before acknowledging a new record or an identical retry,
append syncs the ledger file and the opened directory under the lock.

If either sync fails, append attempts to create `<ledger path>.sync-failed`
with `O_CREAT | O_EXCL | O_NOFOLLOW` and mode `0o644`. The marker holds
one canonical JSON line with `schema` set to
`edgeproof-ledger-sync-failure-v1`, `stage` set to `file` or `directory`,
integer `errno` and `utc` from the injected clock. If append opens the marker,
it attempts to sync it even if writing to it fails. Append then attempts
to sync the parent directory even if opening, writing, syncing or closing
the marker fails. It propagates the original sync `OSError` with an exception
note naming each failed secondary step, including ledger and directory
descriptor closes. Cleanup errors propagate when there is no active sync
error. While the marker exists, append raises `ValueError` naming it before
reading or writing the ledger. Append checks for the marker before opening
the ledger and again after acquiring the lock. Recovery is manual. The
owner restarts, verifies the ledger, then removes the marker.

Verification opens the ledger with `O_RDONLY | O_NOFOLLOW` and reads under
a shared `flock` independently of the marker. It requires a
terminating LF and byte-for-byte canonical encoding on every line, the
correct schema and keys, a valid event sequence and consistent family ID
and hashes. An invalid or torn line raises `ValueError` naming its
1-based line number. Verification leaves the file as found. OS errors
propagate.

#### Family v2 ledger (D-194, D-187)

Family `edgeproof-screen-family-v2` has a separate manifest with exactly one
defined slot. The slot grammar is `<rule>.<portfolio id>`. The manifest
accepts only `R2.fx7xau`. The portfolio ID must differ from every registered
feed ID. The ordered portfolio members are audusd, eurusd, gbpusd, nzdusd,
usdcad, usdchf, usdjpy and xauusd.

The `family_reserved` payload has `slots` and exactly four version pins.
`rule_def_version` is `edgeproof-rule-def-v2`, `null_version` is
`edgeproof-screen-null-v2`, `cost_version` is `edgeproof-screen-cost-v1`
and `schedule_version` is `et17-sched-v1`. The slot carries `slot_id`,
`status`, `definition` and its canonical `sha256`. There is no separate
`slot_defined` event for this initially defined slot.

The definition has exactly the following fields.

| Field | Value |
| --- | --- |
| `schema` | `edgeproof-rule-def-v2` |
| `slot`, `rule` | `R2.fx7xau` and `R2` |
| `lookbacks` | Session lags `[21,63,252]` |
| `target` | `sum(signs)/3`, the exact R2 target from §17.9 |
| `members` | Distinct registered feed IDs in the fixed portfolio order |
| `weighting` | `equal`, with weights implied by the member count |
| `schedule_version` | `et17-sched-v1` |
| `first_key` | The first common lookback-ready month-end, as `YYYY-MM-DD` |
| `null` | Reference `edgeproof-screen-null-v2` |

Check field types exactly both when building the definition and when
accepting a reservation. Booleans are invalid as integers.

The caller injects the v2 ledger path. Use a separate file for each family.
The v2 file uses the same `edgeproof-ledger-v1` envelope, canonical JSON,
hash chain, locks and sync protocol. Record 0 must reserve the expected
family, and every record must carry record 0's family ID. For a foreign
record, the v2 `ValueError` message names the sequence and foreign family.
V1 keeps its legacy message and supplies those details in an exception note.
Check canonical JSON values and encoding before the schema and family.
The v1 ledger treats definition contents and outcome objects as opaque
after the existing envelope, slot, digest and fingerprint checks. The v1
report parser validates outcome semantics.

A v2 outcome requires an object payload, a defined slot and a valid
fingerprint. The ledger imposes no outcome field names or key sets.
Reservation errors identify a missing or extra contract field or the
first mismatched version pin.

The v2 entry point validates the proposed event and clock before opening or
creating the file. A slot event requires an existing ledger. Validate the
stored chain and any conflicting retry under the lock before writing. A
content error raises `ValueError` naming the relevant slot or field and
creates no file. An I/O error propagates as `OSError`, including the shared
sync-failure behavior above. The checks detect corruption, family mixing
and hash-valid reservations with invalid definitions. A consistent
full-chain rewrite requires external anchoring to detect.

### 17.11 Score

Let S be the ET17 close of the first scheduled month-end for which all
required lookback ordinals are nonnegative on the instrument calendar
recomputed in §17.9. R1 and R2 require a session ordinal of at least 252.
R3 requires a zero-based scheduled month-end index of at least 9. Bar
eligibility has no effect on S. The accounting split starts at the last
Monday–Friday ET17 strictly before S. The caller supplies the IS end
`1640988000000` in UTC epoch milliseconds. The accounting bounds must
satisfy the `Split` rules in §17.5.

Score each checkpoint C in `(S, end]` against its immediately preceding
checkpoint, beginning with S as the predecessor. For one full native unit,
the exact return is `(NAV_C − NAV_prev) / mid_prev` in both x1 and x2,
using the native-currency NAV and the predecessor's mark as the denominator.
A stale mark is valid. The score is the exact arithmetic mean of all
interval returns, including flat intervals.

Report `upstream_inconclusive` if the scenario is inconclusive or
unavailable. Otherwise use `no_mark` if any predecessor has no mark,
`short_sample` if there are fewer than 252 intervals, or `no_fill` if
the observed split has no fills, in that order. Keep the score as a
`Fraction`. Display it to six decimal places with one half-even rounding.

#### Family v2 calendar (D-194)

Build each member's ET17 schedule through the last IS key, starting all
calendars on January 1 of the latest permitted member start year. The shared
start must be in 2006 or later. M1 requires identical ordered scheduled
month-end keys across the eight calendars. M2 selects the first of those
keys whose zero-based session ordinal is at least 252 on every calendar.
At construction, read and append, both the computed M2 key and the stored
`first_key` must equal 2006-12-29. Use scheduled sessions without prices.

#### Family v2 portfolio score (D-198)

Take the members, their order and the first key from the validated §17.10
definition. Use the same S, checkpoints and end as above. In each of x1
and x2, compute the exact native change ΔNAV = NAV_C − NAV_prev. Use
the §17.7 profit currency and the following returns.

| Members | Profit | Return |
| --- | --- | --- |
| audusd, eurusd, gbpusd, nzdusd, xauusd | USD | ΔNAV / mid_prev |
| usdcad, usdchf, usdjpy | CAD, CHF, JPY respectively | ΔNAV / mid_C |

For a USD base, translate native profit to USD on a notional of one USD
at the mark used for NAV_C. Stale marks remain valid. At each checkpoint
sum the eight returns in portfolio order and divide by eight. The score
is the arithmetic mean over (S, end], equivalently the mean of the eight
member means. Use exact fractions throughout, including flat intervals.
Round once for display to six decimal places, half even.

Apply §17.8 separately to x1 and x2. Check `upstream_inconclusive`,
`no_mark` and `short_sample` in that order using the conditions above.
For the first applicable reason report the first affected member in
portfolio order. Use `no_fill` only if no member has a fill.

These in-process checks detect wiring errors. Require exactly the ordered
members, matching swap profit currencies, identical checkpoint timestamps,
S, end and scheduled month-end keys. Holdings and decided targets are
integers from −3 to 3 in thirds. Reject booleans. Derive each complete
quarter's eight three-bit masks from the member records. On a violation
raise `ValueError` with the member ID and field in the message, including
the quarter for stratum errors. Bind the null configuration as below.
These checks cannot detect wrong prices or an incorrect but internally
consistent swap file. Those checks rely on the manifests and §17.7
SHA-256. Stored-result parsing belongs to PR 4.

### 17.12 Null

Build a tape once from the §17.5 execution and §17.6–17.7 valuation rules.
Capture the fill opportunity or its absence for each decision time,
the marks and their availability, and the swap cash amount per side
per checkpoint for one native unit. Replay x1 in one pass over the
checkpoints for each target path. The theoretical null may stay flat
throughout. An observed x1 that passes §17.11 supplies enough intervals
and predecessor marks for every replay because these inputs are fixed.
A replay is invalid when the equivalent x1 accounting scenario would
be inconclusive.

Group the scheduled candidates by calendar year and quarter using their
ET month-end keys. A block contains all three months of a quarter only
when each timestamp is in `[S, end)`. Targets of partial quarters stay
fixed. A complete block's mask is the chronological tuple of three
integers with 1 for `decided` and 0 otherwise. The stratum is the pair
`(quarter, mask)` with quarter numbered 1 through 4. Within a stratum,
list blocks chronologically as both sources and destinations. Destination
slot k receives the permuted source block at index k, copying its decided
targets to the destination's own timestamps. A non-decided month creates
no decision and holds.

Use the supplied fingerprint as a 64-character lowercase hexadecimal
string decoded to 32 bytes. Any other fingerprint raises `ValueError`.
For draw d from 0 through 998, start a counter at zero and visit strata
in lexicographic `(quarter, mask)` order. Apply descending Fisher–Yates
to the chronological list of source blocks. For i from the final index
down to 1, draw j uniformly from 0 through i and swap indices i and j.
For any n = i + 1, hash the concatenation of the byte string
`b"EdgeProof/B\x2d99-1/null/v1\x00"`, the decoded fingerprint,
the four-byte unsigned big-endian draw and the eight-byte unsigned
big-endian counter with SHA-256. Increment the counter on every attempt.
Read the digest as an unsigned big-endian integer v. If
`v < (2**256 // n) * n`, use `j = v % n`. Otherwise draw again.
The counter continues across strata. A singleton consumes no random values.

For the fingerprint formed by bytes `00` through `1f`, use the following
strata with zero-based source indices in chronological order.

| Stratum | Block years | Target tuples in order |
| --- | --- | --- |
| Q1, (0,1,1) | 2018, 2020 | (–,−3,2), (–,3,−2) |
| Q1, (1,0,1) | 2019, 2021 | (−3,–,1), (1,–,−2) |
| Q2, (1,1,1) | 2017–2020 | (0,0,0), (1,0,−1), (2,0,−2), (3,0,−3) |
| Q3, (0,1,0) | 2017–2019 | (–,0,–), (–,1,–), (–,2,–) |
| Q4, (1,1,1) | 2017 | (0,−3,3) |

In this fixture S is February 28, 2017 ET17 and end is December 31,
2021 ET17. The January 2017 candidate is outside scoring. February and
March 2017 targets are fixed at −1 and +1. The October 2021 and terminal
December 2021 targets are fixed at +3 and −3, and November has no decision.
The source indices assigned to destinations are as follows.

| Draw | Q1, (0,1,1) | Q1, (1,0,1) | Q2 | Q3 | Q4 |
| --- | --- | --- | --- | --- | --- |
| 0 | 0,1 | 1,0 | 1,3,0,2 | 0,1,2 | 0 |
| 1 | 1,0 | 0,1 | 0,2,1,3 | 1,2,0 | 0 |
| 2 | 0,1 | 0,1 | 2,0,1,3 | 2,1,0 | 0 |
| 3 | 1,0 | 0,1 | 0,1,3,2 | 1,2,0 | 0 |
| 4 | 0,1 | 0,1 | 0,3,1,2 | 1,2,0 | 0 |
| 998 | 1,0 | 1,0 | 2,0,3,1 | 1,0,2 | 0 |

The exact number of distinct assignments is the product, over strata,
of `n! / product(m_i!)` for n blocks and multiplicities m_i of identical
target tuples. Use p = 1 and `observed_inconclusive` when the observed
x1 score is unavailable. For an orbit below 780 use p = 1 and
`small_orbit` without drawing. Otherwise perform 999 independent
draws with replacement, including possible identities. Use p = 1 and
`null_invalid` if any replay is invalid. On completion, count b null
scores greater than or equal to the observed x1 score, including ties,
and set p to the exact fraction `(1 + b) / 1000`.

#### Family v2 null contract (D-194)

The v2 fingerprint uses a `null` object with `version` equal to
`edgeproof-screen-null-v2`, `domain` equal to
`EdgeProof/screen-family-v2/null`, integer `draws` equal to 9999 and
integer `min_orbit` equal to 780. Draw indices range from 0 through 9998.
On completion the exact p is `(1 + b) / 10000` for an integer b from 0
through 9999 inclusive. The stored p for b = 9999 is `"1"`.

#### Family v2 joint null (D-198)

Keep partial quarters fixed. Group complete quarters in [S, end) by
`(quarter, (mask_audusd, …, mask_xauusd))`. Sort lexicographically by
quarter, then by the masks in definition order, each chronological with
0 before 1. A destination receives one entire source block across all
eight members at its own timestamps. A non-decided month holds. In the
orbit product above, count two blocks as identical only when their
ordered tuples of eight target tuples agree.

Use the fixed v2 null configuration for the domain, draw count and
minimum orbit. For each draw 0 through 9998 use the descending
Fisher–Yates procedure and rejection rule above, with one counter
continuing across strata. Hash the ASCII domain
`EdgeProof/screen-family-v2/null` followed by one NUL byte, the decoded
32-byte fingerprint, the unsigned four-byte big-endian draw and the
unsigned eight-byte big-endian counter.

Use the §17.11 portfolio x1 observation. If unavailable return
`observed_inconclusive`. Below 780 assignments return `small_orbit`
without draws. Build one unchanged v1 tape per member. Replay x1 with
the v2 denominators and no fill requirement. Stop at the first invalid
member replay with `null_invalid`. Each such inconclusive branch gives
p = 1. Otherwise count every joint score at least as large as observed,
including ties, in b and return (1 + b) / 10000.

For fingerprint bytes `00` through `1f`, use these complete blocks.
The December 2006 target is fixed at −3 for all members. In each stratum
let k be the zero-based chronological source index. Mask 111 gives
targets (1, 0, k) and 011 gives (hold, 0, k). The orbit is 864.

| Stratum | Years | audusd | eurusd | Each remaining member |
| --- | --- | --- | --- | --- |
| A, Q1 | 2007–2009 | 011 | 111 | 111 |
| B, Q1 | 2010–2012 | 111 | 011 | 111 |
| C, Q2 | 2013–2016 | 011 | 011 | 111 |

Each digit gives the source index at the next chronological destination.

| Draw | A | B | C |
| --- | --- | --- | --- |
| 0 | 102 | 102 | 2130 |
| 1 | 210 | 012 | 1032 |
| 2 | 120 | 012 | 3210 |
| 3 | 021 | 120 | 3120 |
| 4 | 201 | 201 | 1023 |
| 9998 | 102 | 012 | 1032 |

The full synthetic fixture counts weekday ET17 boundaries from S through
2021-12-31 inclusive and subtracts one, giving 3915 intervals. For
zero-based member i and checkpoint j, use midpoint ticks
`100001 + 10000*i + j` on the member's three- or five-digit grid, with
bid and ask one tick either side one hour before the checkpoint.
At zero-based month-end m from S use target thirds `(m + i) % 7 − 3`.

### 17.13 Multiple testing and promotion

Use the neutral exact Holm adjustment shared with card verdicts (§14).
For p-values in ascending order with declaration order at ties, take the
running maximum of each rank's p-value multiplied by the number of
hypotheses at or after that rank, capped at 1. Return adjusted values
in the original order. Accept only `Fraction` probabilities in `[0, 1]`
for p-values and caller-supplied alpha. Reject when adjusted p is at
most alpha.

For screening, adjust all 39 x1 p-values in §17.10 declaration order
with alpha 1/20. A missing slot contributes p = 1 and any unknown slot
raises `ValueError`. Promote a slot exactly when its x1 score is
conclusive, family Holm rejects for that slot, and its x2 score is
conclusive and strictly positive. These computations are pure and create
no ledger events.

#### Family v2 disclosure (D-194, D-187)

Derive the cumulative slot count from both manifests and assert that the
frozen family v1 manifest still has 39 slots. The cumulative count is 40,
the v2 Holm family size is 1 and alpha is exactly 1/20. Use only the v2
slots for the v2 adjustment.

### 17.14 Runner

Run the commands with `uv run --locked --managed-python python -m
engine.screening.runner` followed by `extract --data-dir D`, `run --data-dir D
--ledger L`, or `report --ledger L --out O`. The Python API takes paths,
and the evaluation API takes the ledger clock and code provenance. The
runner never calls the holdout access functions, parses locked price or
volume, or yields a minute open at or after the cut. The IS APIs may check
the first cut-row timestamp and hash the source as opaque bytes under
§17.4. The score split ends at the cut `1640988000000`.

#### Extracts

Only the data owner runs `extract`. The target layout is
`D/is-extracts/<ins>/<ins>-m1-<side>-is-v1.csv` for the eight instruments
used by R1–R3 and both bid and ask. If any destination or
`D/is-extracts/IS-MANIFEST.sha256` exists, raise `ValueError` listing all
such paths before writing anything. For each relative path in byte order,
create its parent directories with mode `0o755` and call `extract_is`
with the Dukascopy source path, instrument, `D/dukascopy/MANIFEST.sha256`,
and destination. After all 16 extracts succeed, create `IS-MANIFEST.sha256`
with `O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW`, mode `0o644`. Write it in
one write, then sync the file and its directory. It contains exactly 16
lines of the lowercase 64-character SHA256, two spaces and the relative
extract path. The paths are in byte order. Every line ends in LF, including
the last, and the file contains nothing else. On error, the owner manually
removes any already-written extracts before attempting a new extraction.

#### Evaluation order

1. Validate the arguments. The CLI requires a clean Git worktree, using
   `git status --porcelain --untracked-files=all` before opening inputs.
   Provenance records the 40-character lowercase hexadecimal Git commit,
   installed `engine` version, and Python language version.
2. Parse the IS manifest strictly before hashing any extract. A format
   error identifies the line. Hash the 16 extracts as opaque whole-file
   bytes and compare them to the manifest, identifying the file on a
   mismatch. Read the 16 corresponding source basename digests from
   `D/dukascopy/MANIFEST.sha256` and load the pinned snapshot from
   `D/swaps/edgeproof-swaps-20261210-1003-v2.tsv`. This stage parses no prices.
3. Compute each defined slot's calendar, score window and fingerprint
   before verifying the ledger or reading price rows. The calendar begins
   at the instrument's permitted first key and ends at inclusive ET key
   `2021-12-31`. The D1 window is in IS mode and observes bars as of
   `1640988000000`, the final IS bar's close.
4. Verify the ledger. A missing file is equivalent to an empty ledger.
   If records exist, record 0 must be `family_reserved` and its canonical
   payload must match the family manifest. Before reading price rows,
   check every existing outcome's fingerprint against its slot and raise
   `ValueError` identifying the slot on conflict. If the ledger is empty,
   append `family_reserved` with the family manifest. The 20 R1–R3 slots
   are defined in the manifest and need no `slot_defined` events.
5. Visit the 20 defined slots in declaration order. Mark existing
   outcomes `already_recorded` and skip evaluation for them. For each
   other slot, stream the bid extract into `build_d1_bars`, then evaluate
   its rule with the prepared calendar, bars and scoring split. Pass the
   decisions to `account_screening` with the pinned swap spec and fresh
   paired bid and ask IS streams. Calculate the observed scores. Build the
   replay tape with the decided timestamps, the same swap spec and another
   fresh pair of streams, and pass the tape, rule records, x1 score and
   fingerprint to the block-null test. Keep each full M1 side as a stream.
   Inconclusive scores and p = 1 null reasons are valid outcomes. The CLI
   rechecks that the worktree is clean and the commit still matches the
   provenance before immediately appending the outcome.

#### Fingerprint and outcomes

The fingerprint is the lowercase SHA256 of the ledger's canonical JSON
bytes for the following object. Each digest map contains only the slot
instrument's own bid and ask basenames. Numeric fields are integers.

| Field | Value |
| --- | --- |
| `schema`, `slot_id` | `edgeproof-trial-fp-v1` and the slot ID |
| `code` | `commit` and `engine_version` from provenance |
| `data` | `cut_ms` = `1640988000000`, `source_sha256` and `is_extract_sha256` |
| `slice` | `schedule_version` = `et17-sched-v1`, `rule_def_sha256` from the reservation, `first_key` as `YYYY-MM-DD`, and UTC ms fields `score_start_ms`, `split_start_ms`, `split_end_ms` |
| `cost` | `version` = `edgeproof-screen-cost-v1`, `swap_sha256` = the pinned swap digest |
| `null` | Fixed null configuration below |

```json
{"version":"edgeproof-screen-null-v1","domain":"EdgeProof/B-99-1/null/v1","draws":999,"min_orbit":780}
```

An outcome uses the ledger's canonical JSON encoding and has exactly these
fields. A present `x1.score` or `x2.score` is an exact lowercase hexadecimal
fraction (D-184). Its string must fully match the ASCII pattern
`(?:0x0/0x1|-?0x[1-9a-f][0-9a-f]*/0x[1-9a-f][0-9a-f]*)`.
The denominator is explicit and positive, and the numerator and denominator
have greatest common divisor 1. Zero is `0x0/0x1`. Format both components
in base 16 and parse each with `int(component, 16)`. A conclusive exact
score must satisfy `abs(score) < 10**6` (D-184 addendum). The runner checks
the Fraction before encoding it or computing its display. An out-of-domain
score raises `ValueError` with the note `slot <id>` and the slot appends
no outcome. Probabilities use
decimal `str(Fraction)` in canonical lowest terms, with syntax matching
`^-?[0-9]+(/[1-9][0-9]*)?$`. Floating-point JSON values are invalid.

| Field | Value |
| --- | --- |
| `schema`, `slot_id`, `rule`, `instrument` | `edgeproof-screen-outcome-v2` and the slot identity |
| `provenance` | `commit`, `engine_version`, `python_version` |
| `window` | `score_start_ms`, `split_start_ms`, `split_end_ms` in UTC ms |
| `bars` | `total`, `eligible` |
| `rule_records` | `decided`, `skipped_month_end`, `undefined_lookback` |
| `execution` | `fills`, `zero_spread_fills`, `expired`, `split_end`, `no_orders`, `wait_ms_max` (null without fills) |
| `x1`, `x2` | `status`, `score`, `display`, `reason`, `issues` (array of `reason` and `timestamp_ms` objects) |
| `null` | `p`, `reason`, `assignments`, `exceedances` |
| `caveats` | Array of the four caveat IDs below, in that order |

Use null for absent `score`, `display`, `reason`, `assignments` and
`exceedances`. Holm and promotion appear only in the report.

#### Report

Verify the ledger and require a valid reservation at record 0. Read the
defined-slot outcomes and strictly re-parse their payloads using
`edgeproof-screen-outcome-v2`. Raise `ValueError` naming the slot for
other outcome versions, including v1, or for a malformed payload.
For each scenario, require a score exactly when status is `ok` and reason
is null. An absent score requires a reason from §17.11 and a null display.
After hexadecimal decoding, require `abs(score) < 10**6` by exact Fraction
comparison before comparing the display (D-184 addendum). An out-of-domain
score raises `ValueError` naming the slot before any output file is created.
Recompute the display from the reconstructed exact score using §17.11's
six-decimal half-even rounding and require it to match the stored display.
A nonempty issues array requires a null score and `upstream_inconclusive`.
Reject a stored `p` string longer than nine characters before decimal
parsing. Require the null fields to match §17.12 and the recorded x1 status.
An inconclusive x1 requires `observed_inconclusive`, p = 1 and null
assignments and exceedances. With x1 `ok`, `small_orbit` requires integer
assignments below 780, and `null_invalid` requires integer assignments
of at least 780. Both require p = 1 and null exceedances. A completed
null requires x1 `ok`, a null reason, integer assignments of at least
780, integer exceedances b from 0 through 999, and exact p = (1 + b) / 1000.
Adjust p-values with family Holm over all 39 slots, supplying p = 1 for
missing slots. Rebuild the observed scores from the recorded score fields
and apply §17.13's promotion rule. The ledger is read-only in this command.

Open O with `O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW`. An existing
destination is an error. The file is canonical JSON followed by LF, with
`schema` = `edgeproof-screen-report-v1`, `ledger_head` = the verified
ledger head, `complete` = whether all 20 defined slots have an outcome,
`slots` = all 39 slot objects in declaration order, and `caveats` = the
object mapping the IDs below to their full texts. Each slot object contains
`slot_id`, reservation `status` (`defined`, `declared` or `pending`),
`recorded`, `x1` and `x2` (each with `display` and `reason`), `p`,
`adjusted_p`, `reject` and `promoted`. An unrecorded slot has null display
and reason for both scenarios and is not promoted.

- `null_regime_drift` — The quarter-block null assumes target blocks are exchangeable across years within quarter-of-year and availability mask; regime drift across years can violate this.
- `lookback_spans_quarters` — R1–R3 lookbacks span quarter boundaries, so block swaps change position persistence and carry and flip costs.
- `mask_merges_skip_undefined` — The availability mask merges skipped month-ends and undefined lookbacks.
- `orbit_size_not_exchangeability` — The 780-assignment floor measures orbit size, not exchangeability.

#### Errors and resumption

Evaluation writes nothing before ledger verification in step 4. Content,
validation and conflict errors use `ValueError`. I/O errors propagate as
`OSError` with the ledger fail-stop marker behavior in §17.10. Exceptions,
including `KeyboardInterrupt`, propagate without replacement or retry.
For a per-slot evaluation error, attach the note `slot <id>`. A failed slot
does not append a partial outcome. Earlier outcomes remain in the ledger
and a rerun checks their fingerprints before resuming the unrecorded slots.

#### Family v2 null validation (D-194)

Select the probability parser and null configuration from the family ID
in record 0's envelope. Ignore payload fields for this selection. Validate
observed status, reason, p, exceedance count b, orbit size and null
configuration as explicit inputs. The configuration must match §17.12
with exact field types. The v2 outcome schema and its wiring to this
validation belong to a later contract.

The v2 p parser rejects strings longer than ten characters before conversion.
It accepts ASCII decimal probabilities in `[0, 1]` in canonical
`str(Fraction)` form using the decimal grammar above. It rejects floating
point p, assignment counts and exceedance counts. For a conclusive
observation, a completed null has a null reason, integer assignments of at
least 780 and the exact p and integer b from §17.12.
The branches `small_orbit` and `null_invalid`
require p = 1 and null exceedances. `small_orbit` has a nonnegative integer
assignment count below 780 and `null_invalid` has an integer count of at
least 780. An inconclusive observation requires `observed_inconclusive`,
p = 1 and null assignments and exceedances.

#### Family v2 commands

Use `python -m engine.screening.runner_v2` with one of the following commands.

| Command | Contract |
| --- | --- |
| `reserve --ledger L` | Append the §17.10 v2 reservation only to a missing or empty ledger. Read no prices. |
| `extract --data-dir D` | Create all 16 IS prefixes under `D/is-extracts-v2`. |
| `run --data-dir D --ledger L` | Record or resume the single defined slot `R2.fx7xau`. |
| `report --ledger L --out O` | Read the reserved ledger and create one exclusive JSON report. |

Extract uses the same destination preflight, exclusive writes, byte prefix,
manifest format and sync rules as family v1. Use only the new root for
`<ins>/<ins>-m1-<side>-is-v1.csv` and `IS-MANIFEST.sha256`. Read the six
nzdusd, usdcad and usdchf source hashes from `D/dukascopy/MANIFEST-fx3.sha256`
and the ten remaining hashes from `D/dukascopy/MANIFEST.sha256`.

#### Family v2 run order

This is an explicit exception to §17.14 evaluation step 3. The code group
of a previous observation comes from the verified ledger.

1. Parse the IS manifest, verify opaque extract hashes, read source digests
   and load the pinned swaps. Build every non-code fingerprint group from
   current inputs before ledger verification. Use the v1 fingerprint table
   with schema `edgeproof-trial-fp-v2`, slot `R2.fx7xau`, all 16 basenames
   in each digest map, the v2 definition hash, shared first key and window,
   v1 cost and swap pins and the §17.12 v2 null configuration.
2. Both run and report require an existing reservation. Verify L with
   `verify_ledger_v2`, reject any other family, select `probability_contract`
   from record 0 and strictly parse every stored outcome. A missing or
   empty ledger raises `ValueError`. Report needs no data directory.
3. Rebuild the lowercase canonical SHA256 fingerprint with the stored
   `commit` and `engine_version` and current groups. A mismatch raises
   `ValueError` naming the slot before parsing prices. Skip a match without
   evaluating, appending or requiring the same current code.
4. For a new outcome use the current clean HEAD and installed engine version.
   Python is descriptive and excluded from the fingerprint. Build own bid
   D1 bars on the shared 2006-01-01 calendars. Apply R2 at every scheduled
   month-end from 2006-12-29 through the cut, retaining non-decisions.
   Account only decided targets with fresh paired streams. Use §17.11
   portfolio scores and §17.12 joint null with fresh replay streams and
   this fingerprint. Validate the outcome and recheck clean HEAD immediately
   before append. The §17.14 error, slot note and fail-stop rules apply.

These checks detect corruption, family mixing, hash-valid outcomes that
violate the schema and changes to bound data, slice, cost or null inputs
on resume. They cannot prove that the recorded commit produced the result
or detect a consistent full-chain rewrite without external anchoring.

#### Family v2 outcome

Require exactly the following keys and nested fields in canonical JSON.

| Field | Value |
| --- | --- |
| `schema`, `slot_id`, `rule`, `portfolio_id` | `edgeproof-screen-family-v2-outcome-v1`, `R2.fx7xau`, `R2`, `fx7xau` |
| `provenance` | `commit` (40 lowercase hex digits), nonempty `engine_version` and `python` strings |
| `window` | The three UTC ms fields above, equal to the shared §17.11 window |
| `members` | In definition order, each with `instrument`, `bars`, `rule_records`, `execution`, `x1_issues`, `x2_issues` |
| `x1`, `x2` | `status`, `score`, `display`, `reason`, `member` |
| `null` | `p`, `reason`, `assignments`, `exceedances`, `config` |
| `caveats` | The four v1 IDs in order followed by `lookback_conservative` |

Use the v1 count and wait fields. Bar and candidate totals match the shared
schedule. Eligible bars and zero-spread fills cannot exceed their totals.
Execution events account for every decision. Each scenario issue array
holds accounting issues as `reason` and `timestamp_ms` objects. Without
accounting issues, record a single `no_mark` at the first missing checkpoint
or `short_sample` at the end when applicable, otherwise an empty array.

Reconstruct each scenario independently in §17.11 priority order from
accounting issues, missing marks and short samples, choosing the first
affected member in definition order. Only then apply `no_fill` if all
members lack fills. Use null member for `no_fill` and success. Require
`ok` exactly for a present canonical v1 hexadecimal score in the same
domain, matching six-place half-even display and null reason. Otherwise
require `inconclusive`, the derived reason and null score and display.

Before append, on resume and on report, validate p with the selected
parser and call `parse_null_v2` with x1 status, reason, p, exceedances
as b, assignments as orbit and the stored config. Apply D-194 above.

#### Family v2 report

Preflight O and write exclusive canonical JSON plus LF. Include `schema`
= `edgeproof-screen-report-v2`, `ledger_head`, `complete`, `slot`,
`provenance`, `caveats` and `disclosure`. Use the v1 slot summary fields
with `member` added to each scenario. Use exact Holm for one p at 1/20
and §17.13 promotion with exact x2. Include stored provenance and envelope
fingerprint together. Without an outcome, provenance and scenario fields
are null, p and adjusted p are 1, and recorded, complete, reject and
promoted are false.

Always include portfolio caveat texts covering regime drift, lookbacks
crossing quarters, merged skip and undefined masks, and the limits of
orbit size. For `lookback_conservative` use “The quarter-block null is
conservative when lookbacks span the same quarter of the prior year.”

Always disclose §17.13 counts as `cumulative_trials` 40, `v1_trials` 39,
`v2_family_size` 1, `alpha` "1/20", `selected_after_v1` true,
`shared_members` [audusd, eurusd, gbpusd, usdjpy, xauusd] and `text`
“R2.fx7xau was chosen after reviewing v1 results on the same in-sample period
(before 1640988000000). Five of eight members were also in v1. The two
families declared 39 + 1 = 40 trials cumulatively. V2 tests one slot at
alpha 1/20. Confirmation requires the holdout and a 3–6 month paper run.”
