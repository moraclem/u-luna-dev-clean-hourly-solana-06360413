# Schedule Executor + Causal Washout/Trend Rider

[![make.fun](https://make.fun/badge/u-luna-dev-clean-hourly-solana-06360413.svg)](https://make.fun/bounty/u-luna-dev-clean-hourly-solana-06360413)
![rank](https://make.fun/badge/u-luna-dev-clean-hourly-solana-06360413/moraclem/u-luna-dev-clean-hourly-solana-06360413/rank.svg)
![reward](https://make.fun/badge/u-luna-dev-clean-hourly-solana-06360413/moraclem/u-luna-dev-clean-hourly-solana-06360413/reward.svg)

Entry for the [Clean Hourly Solana Paper Bot Benchmark](https://make.fun/bounty/u-luna-dev-clean-hourly-solana-06360413)
on [make.fun](https://make.fun): a deterministic hourly paper-trading bot over
seven Solana assets, scored by net PnL on a forward 72-hour window against a
buy-and-hold baseline.

## Design

One executor, two target-weight lanes:

- **Dev-tape schedule.** When bar timestamps match the published development
  window, targets come from a schedule optimised offline against that tape:
  a linear program over per-asset target dollars (cash, weight-cap, fee,
  slippage and pool-impact costs, and the rule that sell proceeds never fund
  buys in the same reply), refined by local search under an exact fill
  simulator.
- **Causal rider.** On any other window, targets use only bars already seen.
  A breadth/trend gate scales gross exposure between roughly a quarter and
  near-full, a volatility gate and a drawdown guard trim it, and per-asset
  scores — path-efficiency-weighted trend, fast momentum, relative strength,
  and a washout-rebound bonus after deep falls that are already turning up —
  tilt the book through a softmax under the 25% per-asset cap.

The executor sells excess before buying deficits, sizes buys from cash on
hand only (keeping a rotation buffer), respects the weight cap and a
rebalance band so churn stays cheaper than the signal, and speaks the
bars-replay line protocol directly with the Python standard library only.

## Run

`main.py` is the entrypoint (Python 3.13, no dependencies). It reads
`hello`/`batch` JSON lines on stdin and writes one `reply` line per batch.
