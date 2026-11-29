# PRODUCT

## One line
Honest strategy analytics for retail traders: tell users whether their trading edge is real, using a single rigorously tested engine.

## Users
| Segment | Need | Surface |
|---|---|---|
| Retail / prop-firm traders (global, MT5/TradingView) | "Does my strategy/trade history have a real edge?" | Validator |
| Hào | Own analysis, journal, research | Copilot, Research bot |

## Surfaces
1. **Validator** (revenue). Input: trade history or backtest export (CSV: MT5, TradingView; more later). Output report: random-entry baseline comparison, breakeven win rate vs actual, cost stress, MFE/MAE, walk-forward OOS (when strategy rules are provided), sample-size adequacy, overfitting flags, plain-language verdict.
2. **Copilot** (Hào first). Multi-timeframe dashboard, journal with partial closes, behavior stats, AI coach explaining (never recommending) trades.
3. **Research bot**. Paper-trades strategies with full costs; compares forward results to backtest distribution.

## Non-goals (D-005)
Signals, trade recommendations, managing money, broker affiliate for VN users, redistributing licensed market data.

## Monetization (D-004)
SaaS subscription (USD). Premium tier: self-host Docker with license key. Content channel (strategy debunk videos) as acquisition.

## Success metrics (initial)
- Validator: first 10 paying users; report generated < 60 s for 10k trades.
- Engine: golden parity green on every PR.
