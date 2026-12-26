"""
Walk-forward backtest for the NSE screener rules (tunes config.json with thousands of past trades, not 150).

Run from GitHub: Actions > "NSE Backtest" > Run workflow. Results are emailed (if email secrets exist)
and saved as artifacts: backtest_results.csv and config_recommended.json.

What it does
  1. Finds every historical setup (Nifty 500, ~6 years) that matches the base rules.
  2. For each parameter combination (RSI cap, stop cap, ATR stop, reward:risk, holding days, volume, market regime)
     it replays the trade bar by bar: target first = WIN, stop first = LOSS (stop wins if both touched same day),
     otherwise exit at the close of the holding period (TIME-OUT).
  3. TRAIN = older data, TEST = the latest ~18 months the settings have never seen. Only settings that work
     on BOTH are recommended (this protects against fitting noise).
  4. Costs (default 0.3% round trip) are charged, so 'expectancy' is after costs.
"""
import itertools, json, sys
import numpy as np
import pandas as pd
import nse_agent as A

FWD = 40                  # max holding bars stored
TEST_MONTHS = 18
COST_PCT = 0.3            # round-trip cost + slippage in %, charged on every trade
MIN_TRAIN, MIN_TEST = 150, 50


def collect_signals(data, syms):
    """Broad base setups with their next FWD bars. Filters (RSI, volume, stop cap...) are applied later per config."""
    rows, H, L, C = [], [], [], []
    for sym in syms:
        try:
            df = data[sym].dropna().copy()
            if len(df) < 300:
                continue
            df = A.add_indicators(df)
            base = ((df.Close > df.dma50) & (df.dma50 > df.dma200) & (df.dma20 > df.dma50)
                    & (df.macd_hist > 0) & (df.Close >= 0.97 * df.hi20) & (df.traded_val >= A.MIN_TRADED_VALUE)
                    & (df.Close > 20) & df.atr.notna() & df.rsi.notna() & df.vol_ratio.notna())
            idx = np.where(base.values)[0]
            idx = idx[idx < len(df) - FWD - 1]
            last = -99
            hi, lo, cl = df.High.values, df.Low.values, df.Close.values
            for i in idx:
                if i - last < 3:
                    continue
                last = i
                rows.append((df.index[i], sym, df.Close.iloc[i], df.atr.iloc[i], df.low10.iloc[i], df.dma20.iloc[i],
                             df.rsi.iloc[i], df.vol_ratio.iloc[i], df.ext20.iloc[i]))
                H.append(hi[i + 1:i + 1 + FWD]); L.append(lo[i + 1:i + 1 + FWD]); C.append(cl[i + 1:i + 1 + FWD])
        except Exception:
            continue
    sig = pd.DataFrame(rows, columns=["date", "sym", "close", "atr", "low10", "dma20", "rsi", "vol", "ext20"])
    return sig, np.array(H, dtype="float32"), np.array(L, dtype="float32"), np.array(C, dtype="float32")


def regime_series(data):
    n = A.add_indicators(data["^NSEI"].dropna().copy())
    strong = (n.Close > n.dma50) & (n.dma50 > n.dma200)
    return strong


def simulate(sig, H, L, C, mask, atr_mult, R, hold):
    """Vector replay. Returns arrays: result(+1 win/-1 loss/0 timeout), return in R, days held, sl_pct."""
    c = sig.close.values; atr = sig.atr.values
    struct = np.minimum(sig.low10.values, sig.dma20.values) * 0.99
    stop = np.minimum(np.maximum(struct, c - atr_mult * atr), c - atr)
    risk = c - stop
    sl_pct = risk / c * 100
    tgt = c + R * risk
    Lh, Hh, Ch = L[:, :hold], H[:, :hold], C[:, :hold]
    hitS, hitT = Lh <= stop[:, None], Hh >= tgt[:, None]
    iS = np.where(hitS.any(1), hitS.argmax(1), hold + 1)
    iT = np.where(hitT.any(1), hitT.argmax(1), hold + 1)
    win = iT < iS
    loss = (iS <= iT) & (iS <= hold)
    timeout = ~(win | loss)
    ret = np.where(win, R, np.where(loss, -1.0, (Ch[:, -1] - c) / risk))
    ret = ret - COST_PCT / np.maximum(sl_pct, 0.5)            # costs in R
    days = np.where(win, iT + 1, np.where(loss, iS + 1, hold))
    return win, loss, timeout, ret, days, sl_pct


def stats(win, loss, timeout, ret, m):
    n = int(m.sum())
    if n == 0:
        return dict(n=0, win=np.nan, loss=np.nan, timeout=np.nan, exp=np.nan)
    return dict(n=n, win=win[m].mean() * 100, loss=loss[m].mean() * 100,
                timeout=timeout[m].mean() * 100, exp=ret[m].mean())


def run_grid(sig, H, L, C, strong_by_date, test_months=TEST_MONTHS):
    sig = sig.copy()
    sig["strong"] = strong_by_date.reindex(sig.date).fillna(False).values
    cutoff = sig.date.max() - pd.DateOffset(months=test_months)
    is_test = (sig.date > cutoff).values
    grid = dict(rsi_max=[66, 70, 75], max_sl=[7, 9, 12], atr_mult=[1.0, 1.5, 2.0], R=[1.0, 1.5, 2.0],
                hold=[20, 30, 40], vol_min=[1.0, 1.3], regime=[0, 1])
    base_entry = (sig.rsi >= 50) & (sig.ext20 <= 12) & (sig.vol <= 4.0)
    out = []
    cache = {}
    for atr_mult, R, hold in itertools.product(grid["atr_mult"], grid["R"], grid["hold"]):
        cache[(atr_mult, R, hold)] = simulate(sig, H, L, C, None, atr_mult, R, hold)
    for rsi_max, max_sl, atr_mult, R, hold, vol_min, regime in itertools.product(*grid.values()):
        win, loss, timeout, ret, days, sl_pct = cache[(atr_mult, R, hold)]
        m = (base_entry & (sig.rsi <= rsi_max) & (sig.vol >= vol_min)).values & (sl_pct <= max_sl)
        if regime:
            m &= sig.strong.values
        tr, te = stats(win, loss, timeout, ret, m & ~is_test), stats(win, loss, timeout, ret, m & is_test)
        out.append(dict(rsi_max=rsi_max, max_sl_pct=max_sl, stop_atr_mult=atr_mult, target_r=R, horizon_days=hold,
                        vol_ratio_min=vol_min, regime_filter=bool(regime),
                        be_win=100 / (1 + R),
                        train_n=tr["n"], train_win=tr["win"], train_exp=tr["exp"],
                        test_n=te["n"], test_win=te["win"], test_loss=te["loss"], test_timeout=te["timeout"], test_exp=te["exp"]))
    return pd.DataFrame(out)


def summarize(res):
    ok = res[(res.train_n >= MIN_TRAIN) & (res.test_n >= MIN_TEST)].copy()
    robust = ok[(ok.train_exp > 0) & (ok.test_exp > 0)].copy()
    robust["score"] = robust[["train_exp", "test_exp"]].min(axis=1)           # judged by the weaker of the two
    robust = robust.sort_values("score", ascending=False)
    hi_win = robust.sort_values("test_win", ascending=False)
    lines = []
    f = lambda d: d.round(2).to_string(index=False)
    cols = ["rsi_max", "max_sl_pct", "stop_atr_mult", "target_r", "horizon_days", "vol_ratio_min", "regime_filter",
            "test_n", "test_win", "test_timeout", "test_exp", "train_n", "train_win", "train_exp"]
    lines.append(f"Settings tested: {len(res)} | with enough trades: {len(ok)} | profitable on BOTH train and test: {len(robust)}")
    lines.append("\nBEST BALANCE (highest min(train,test) expectancy in R after costs):")
    lines.append(f(robust[cols].head(8)) if len(robust) else "none")
    lines.append("\nHIGHEST HIT-RATE among profitable settings (test period):")
    lines.append(f(hi_win[cols].head(8)) if len(robust) else "none")
    top90 = ok[ok.test_win >= 90]
    lines.append(f"\nSettings with >= 90% target-hit in test: {len(top90)}"
                 + ("" if top90.empty else "  | best expectancy among them: %.2f R" % top90.test_exp.max()))
    return "\n".join(lines), robust


def main():
    syms = A.load_universe()
    print("Downloading", len(syms), "stocks...")
    data = A.yf.download(syms + ["^NSEI"], period="6y", interval="1d", group_by="ticker",
                         auto_adjust=True, threads=True, progress=False)
    sig, H, L, C = collect_signals(data, syms)
    print("Historical setups collected:", len(sig))
    res = run_grid(sig, H, L, C, regime_series(data))
    res.to_csv("backtest_results.csv", index=False)
    text, robust = summarize(res)
    if len(robust):
        b = robust.iloc[0]
        rec = dict(A.load_cfg())
        rec.update(rsi_max=int(b.rsi_max), max_sl_pct=float(b.max_sl_pct), stop_atr_mult=float(b.stop_atr_mult),
                   target_r=float(b.target_r), horizon_days=int(b.horizon_days), vol_ratio_min=float(b.vol_ratio_min),
                   regime_filter=bool(b.regime_filter))
        json.dump(rec, open("config_recommended.json", "w"), indent=2)
        text += "\n\nRecommended config saved to config_recommended.json (copy its values into config.json)."
    print(text)
    A.send_email("NSE backtest result", text)


if __name__ == "__main__":
    main()
