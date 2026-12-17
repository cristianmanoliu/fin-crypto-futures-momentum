# fin-crypto-futures-momentum

Cross-sectional momentum on Kraken perpetual futures (5bp/side) instead of spot (80bp/side — 16× higher).

**Status:** Research / planned. Origin: `fin-crypto-lab` research idea #1 (2026-09-19), where spot momentum failed (test Sharpe 0.20, DSR 0.899) — testing whether lower futures costs preserve the edge.

## Plan (step by step)

1. **Data pipeline (Phase 0):** Add `futures.kraken.com/api/charts/v1/trade/{symbol}/1d` to `kraken_client.py`, download daily OHLCV for all `PF_` pairs, record count/depth, and verify BTC perp vs spot basis is small and mean-reverting.
2. **Signal sweep (Phase 1):** Run the `fin-crypto-lab` grid (90, 180, 365d lookbacks; 6 configs) at 5bp/side on 2022-07 to 2024-06 (train) / 2024-07 to 2026-09 (test).
3. **Honesty gate (Phase 1):** Run DSR, PBO, train/test Sharpe, and kill conditions using `metrics_overfit.py` (verbatim from `fin-equity-lab` — do not modify).
4. **Cost attribution (Phase 1):** Compare any passing config against the matching spot config to verify gains come from lower costs, not the shorter window.
5. **Execution (Phase 2, only if Phase 1 passes):** Weekly rotation on Kraken perps with a funding-rate drag model (directional momentum pays funding, unlike delta-neutral carry).

## Data & venue facts

- **Venue:** Kraken perpetual futures (`PF_` prefix), launched 2022-03-22. Separate API (`futures.kraken.com`, no auth) from spot (`api.kraken.com`).
- **History:** ~1,642 daily candles on BTC perp; 99 pairs with a 90d lookback, 89 pairs with a 180d lookback.
- **Cost:** 5bp/side taker.
- **Train/test split:** 2022-07 to 2024-06 train, 2024-07 to 2026-09 test (`fin-crypto-lab`'s 2017–2022 spot train window leaves futures empty).
- **Key risk:** Only ~4 years of history (2y train) across 6 configs and 3 lookbacks — high overfitting risk and lower conviction than 9 years of spot data.

## Reference

- Liu, Tsyvinski & Wu (2022), "Common Risk Factors in Cryptocurrency" (https://doi.org/10.1093/rfs/hhab066).
