"""
NSE Daily Screener Agent  v2  (data-tuned)
Scans Nifty 500 -> filters -> volatility-based Stop/Target -> historical hit-rate of the SAME rules -> Top 5.
Research tool only. Not investment advice.

v2 changes (from the 150 evaluated trades of v1):
  * v1 used fixed 1:2 R:R with wide stops (avg 11%) and far targets (avg +22%): 59% of trades never resolved.
  * Stop distance is now capped, RSI > 68 (over-extended) is rejected, entries near the 20-DMA are preferred.
  * Hist Win now = % of past similar setups that hit the TARGET BEFORE THE STOP within the horizon (your real KPI).
  * Market regime (Nifty 50 vs 50/200 DMA) is checked; weak market = watchlist only.
  * All numbers live in config.json so backtest.py can tune them without touching code.

Env (optional): EMAIL_USER, EMAIL_APP_PASSWORD, EMAIL_TO, SHEET_WEBHOOK_URL, SHEET_TOKEN
"""
import os, io, json, smtplib, datetime as dt
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import html as _html
import numpy as np
import pandas as pd
import requests
import yfinance as yf

UNIVERSE_URL = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
HEADERS = {"User-Agent": "Mozilla/5.0"}
MIN_TRADED_VALUE = 10e7      # Rs 10 Cr average daily traded value

CFG_DEFAULT = {
    "rsi_min": 50, "rsi_max": 68,
    "vol_ratio_min": 1.2, "vol_ratio_max": 4.0,
    "max_ext20": 12.0,            # max % above 20-DMA (avoid over-extended entries)
    "max_sl_pct": 9.0,            # reject setups whose stop is wider than this %
    "stop_atr_mult": 1.5, "target_r": 1.5, "horizon_days": 30,
    "min_hist_n": 8, "regime_filter": True, "save_when_weak": False, "top_n": 5,
}


def load_cfg():
    cfg = dict(CFG_DEFAULT)
    try:
        with open("config.json") as f:
            cfg.update(json.load(f))
    except FileNotFoundError:
        pass
    return cfg


def load_universe():
    try:
        r = requests.get(UNIVERSE_URL, headers=HEADERS, timeout=30)
        r.raise_for_status()
        return [s + ".NS" for s in pd.read_csv(io.StringIO(r.text))["Symbol"]]
    except Exception as e:
        print("Universe download failed, using universe.txt:", e)
        with open("universe.txt") as f:
            return [l.strip() + ".NS" for l in f if l.strip()]


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def add_indicators(df):
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    df["dma20"], df["dma50"], df["dma200"] = (c.rolling(w).mean() for w in (20, 50, 200))
    df["rsi"] = rsi(c)
    ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    macd = ema12 - ema26
    df["macd_hist"] = macd - macd.ewm(span=9).mean()
    df["vol_ratio"] = v / v.rolling(20).mean()
    df["hi20"] = c.rolling(20).max()
    df["hi252"] = c.rolling(252).max()
    df["traded_val"] = (c * v).rolling(20).mean()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["ext20"] = (c / df["dma20"] - 1) * 100
    df["low10"] = l.rolling(10).min()
    return df


def stop_series(df, cfg):
    """Tighter of (structure stop, ATR stop) but never closer than 1 ATR (avoids noise stop-outs)."""
    c, atr = df["Close"], df["atr"]
    struct = np.minimum(df["low10"], df["dma20"]) * 0.99
    return np.minimum(np.maximum(struct, c - cfg["stop_atr_mult"] * atr), c - atr)


def signal_mask(df, cfg):
    c = df["Close"]
    stop = stop_series(df, cfg)
    sl_pct = (c - stop) / c * 100
    return (
        (c > df["dma50"]) & (df["dma50"] > df["dma200"]) & (df["dma20"] > df["dma50"])
        & df["rsi"].between(cfg["rsi_min"], cfg["rsi_max"]) & (df["macd_hist"] > 0)
        & (c >= 0.97 * df["hi20"])
        & df["vol_ratio"].between(cfg["vol_ratio_min"], cfg["vol_ratio_max"])
        & (df["ext20"] <= cfg["max_ext20"]) & (sl_pct > 0) & (sl_pct <= cfg["max_sl_pct"])
    )


def historical_analog(df, cfg):
    """Past setups of THIS stock (same rules): % that hit target before stop within the horizon."""
    H, R = int(cfg["horizon_days"]), cfg["target_r"]
    c = df["Close"].values; hi = df["High"].values; lo = df["Low"].values
    stop = stop_series(df, cfg).values
    idx = np.where(signal_mask(df, cfg).values)[0]
    idx = idx[idx < len(df) - H - 1]
    wins, rets, last = 0, [], -99
    for i in idx:
        if i - last < 5:                      # count independent setups only
            continue
        last = i
        risk = c[i] - stop[i]
        tgt = c[i] + R * risk
        ret = None
        for j in range(i + 1, i + H + 1):
            if lo[j] <= stop[i]:
                ret = -risk / c[i]; break     # stop first if both touched same day
            if hi[j] >= tgt:
                ret = R * risk / c[i]; wins += 1; break
        if ret is None:
            ret = c[i + H] / c[i] - 1         # time-stop at horizon close
        rets.append(ret)
    n = len(rets)
    if n < 3:
        return np.nan, np.nan, n
    return wins / n, float(np.median(rets)) * 100, n


def market_regime(data):
    try:
        n = add_indicators(data["^NSEI"].dropna().copy())
        r = n.iloc[-1]
        detail = f"Nifty 50: {r.Close:.0f} | 50 DMA {r.dma50:.0f} | 200 DMA {r.dma200:.0f}"
        if r.Close > r.dma50 > r.dma200:
            return "STRONG", detail
        if r.Close > r.dma200:
            return "NEUTRAL", detail
        return "WEAK", detail
    except Exception as e:
        print("Regime check failed:", e)
        return "UNKNOWN", ""


def fundamentals(sym):
    try:
        i = yf.Ticker(sym).info
    except Exception:
        return {}
    return {"roe": i.get("returnOnEquity"), "de": i.get("debtToEquity"),
            "rev_g": i.get("revenueGrowth"), "earn_g": i.get("earningsGrowth"), "sector": i.get("sector")}


# ---------------- scoring (100) : trend 25 + risk 25 + history 30 + volume 10 + fundamentals 10 ----------------
def trend_score(r):
    s = 8 + (4 if r.dma20 > r.dma50 else 0) + (3 if r.macd_hist > 0 else 0) + (3 if r.Close >= 0.97 * r.hi20 else 0)
    s += 7 if r.rsi <= 62 else 4          # v1 data: RSI > 62 resolved worse
    return s


def risk_score(sl_pct):
    return 25 if sl_pct <= 5 else 20 if sl_pct <= 7 else 12 if sl_pct <= 9 else 4


def hist_score(win, med, n, p0):
    if np.isnan(win):
        return 5.0
    edge = np.clip((win - p0) / 0.25, 0, 1) * 20 + np.clip(med / 5.0, 0, 1) * 10
    return float(edge * min(1.0, n / 15))


def vol_score(vr):
    return 10 if 1.3 <= vr <= 3 else 5


def fund_score(f):
    if not f:
        return 4
    s = 4 if (f.get("roe") or 0) > 0.15 else (2 if (f.get("roe") or 0) > 0.10 else 0)
    s += 3 if f.get("de") is not None and f["de"] < 100 else 0
    s += 1.5 if (f.get("rev_g") or 0) > 0.10 else 0
    s += 1.5 if (f.get("earn_g") or 0) > 0.10 else 0
    return s


def main():
    cfg = load_cfg()
    p0 = 1 / (1 + cfg["target_r"])           # break-even hit-rate of the chosen reward:risk
    syms = load_universe()
    print(f"Scanning {len(syms)} stocks | config: {cfg}")
    data = yf.download(syms + ["^NSEI"], period="6y", interval="1d", group_by="ticker",
                       auto_adjust=True, threads=True, progress=False)
    regime = market_regime(data)
    print("Regime:", regime)

    rows = []
    for sym in syms:
        try:
            df = data[sym].dropna().copy()
            if len(df) < 260:
                continue
            df = add_indicators(df)
            r = df.iloc[-1]
            if r.traded_val < MIN_TRADED_VALUE or r.Close < 20:
                continue
            if not signal_mask(df, cfg).iloc[-1]:
                continue
            win, med, n = historical_analog(df, cfg)
            if n >= cfg["min_hist_n"] and win < p0 - 0.05:      # this stock historically fails this setup
                continue
            stop = float(stop_series(df, cfg).iloc[-1])
            sl_pct = (r.Close - stop) / r.Close * 100
            rows.append(dict(sym=sym, close=r.Close, stop=stop, sl_pct=sl_pct,
                             target=r.Close + cfg["target_r"] * (r.Close - stop),
                             rsi=r.rsi, vol_ratio=r.vol_ratio, win=win, med=med, n=n,
                             pre=trend_score(r) + risk_score(sl_pct) + vol_score(r.vol_ratio)
                                 + hist_score(win, med if not np.isnan(med) else 0, n, p0)))
        except Exception:
            continue

    today = dt.date.today().isoformat()
    res = pd.DataFrame(rows)
    if res.empty:
        msg = f"NSE scan {today}: no stock passed the strict filters today. Regime: {regime[0]}. {regime[1]}"
        print(msg)
        send_email(f"NSE Top 5 - {today} (no setups)", msg)
        return

    res = res.sort_values("pre", ascending=False).head(30).copy()
    funds = {s: fundamentals(s) for s in res["sym"]}
    res["score"] = res["pre"] + [fund_score(funds[s]) for s in res["sym"]]
    res["sector"] = [funds[s].get("sector") for s in res["sym"]]

    top, cnt = [], {}
    for _, r in res.sort_values("score", ascending=False).iterrows():       # max 2 per sector
        if cnt.get(r["sector"], 0) < 2:
            top.append(r); cnt[r["sector"]] = cnt.get(r["sector"], 0) + 1
        if len(top) == cfg["top_n"]:
            break
    out = pd.DataFrame(top)
    out["entry_zone"] = (out["close"] * 0.99).round(1).astype(str) + " - " + (out["close"] * 1.005).round(1).astype(str)
    out["stop_loss"] = out["stop"].round(1)
    out["target_1"] = out["target"].round(1)
    out["hist_win%"] = (out["win"] * 100).round(0)
    out["hist_median%"] = out["med"].round(1)
    cols = ["sym", "score", "entry_zone", "stop_loss", "target_1", "rsi", "vol_ratio",
            "hist_win%", "hist_median%", "n", "sector"]
    out = out[cols].round(1)

    out.to_csv(f"top5_{today}.csv", index=False)
    text = (f"NSE Top {len(out)} shortlist - {today}\nMarket: {regime[0]}  {regime[1]}\n\n{out.to_string(index=False)}\n\n"
            f"Exit at close of day {cfg['horizon_days']} if neither target nor stop hit. "
            "Screening output only, not advice. Use stop-loss, size small.")
    print(text)

    if regime[0] == "WEAK" and cfg["regime_filter"] and not cfg["save_when_weak"]:
        print("Weak market: picks emailed as watchlist but NOT saved to the tracking sheet.")
    else:
        try:
            save_to_sheet(out, today)
        except Exception as e:
            print("Sheet save failed (email will still be sent):", e)
    send_email(f"NSE Top {len(out)} - {today} [{regime[0]}]", text, build_html(out, today, regime, cfg))


def _px(v):
    try:
        return f"{float(v):.1f}"
    except Exception:
        return "-"


def _fmt(v, suffix="", dash="-"):
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return dash
        return f"{v:g}{suffix}"
    except Exception:
        return str(v)


def build_html(out, today, regime=None, cfg=None):
    """Banner + table style HTML email (inline CSS so Gmail/Outlook render it)."""
    d = dt.date.fromisoformat(today).strftime("%A, %d %b %Y")
    label, detail = regime or ("UNKNOWN", "")
    palette = {"STRONG": ("#16a34a", "#ffffff", "MARKET STRONG - Nifty above 50 & 200 DMA. Normal position size."),
               "NEUTRAL": ("#fbbf24", "#1f2937", "MARKET NEUTRAL - Nifty below 50 DMA. Use HALF position size."),
               "WEAK": ("#dc2626", "#ffffff", "MARKET WEAK - Nifty below 200 DMA. WATCHLIST ONLY, do not enter."),
               "UNKNOWN": ("#6b7280", "#ffffff", "Market regime unavailable.")}
    banner_bg, banner_fg, banner_text = palette.get(label, palette["UNKNOWN"])
    horizon = (cfg or {}).get("horizon_days", 30)
    rows = ""
    for i, r in enumerate(out.itertuples(index=False), 1):
        name = _html.escape(str(r.sym).replace(".NS", ""))
        sector = _html.escape(str(r.sector) if isinstance(r.sector, str) and r.sector else "-")
        bg = "#ffffff" if i % 2 else "#f5f8fc"
        sc = float(r.score)
        med_color = ('#15803d' if (isinstance(r[8], (int, float)) and not np.isnan(r[8]) and r[8] > 0)
                     else ('#b91c1c' if (isinstance(r[8], (int, float)) and not np.isnan(r[8])) else '#6b7280'))
        badge = "#16a34a" if sc >= 70 else ("#d97706" if sc >= 55 else "#6b7280")
        td = f"padding:12px 8px;border-bottom:1px solid #e5e7eb;font-size:13px;text-align:center;background:{bg};"
        rows += (
            f"<tr>"
            f"<td style='{td}font-weight:bold;color:#0b3d91;'>{i}</td>"
            f"<td style='{td}text-align:left;'>"
            f"<a href='https://www.tradingview.com/chart/?symbol=NSE:{name}' "
            f"style='color:#0b3d91;font-weight:bold;font-size:15px;text-decoration:none;'>{name}</a>"
            f"<br><span style='color:#6b7280;font-size:11px;'>{sector}</span></td>"
            f"<td style='{td}'><span style='background:{badge};color:#fff;padding:3px 9px;"
            f"border-radius:10px;font-weight:bold;'>{_fmt(sc)}</span></td>"
            f"<td style='{td}'>{_html.escape(str(r.entry_zone))}</td>"
            f"<td style='{td}color:#b91c1c;font-weight:bold;'>{_px(r.stop_loss)}</td>"
            f"<td style='{td}color:#15803d;font-weight:bold;'>{_px(r.target_1)}</td>"
            f"<td style='{td}'>{_fmt(r.rsi)}</td>"
            f"<td style='{td}'>{_fmt(r.vol_ratio, 'x')}</td>"
            f"<td style='{td}'>{_fmt(r[7], '%')}</td>"
            f"<td style='{td}color:{med_color};font-weight:bold;'>{_fmt(r[8], '%')}</td>"
            f"<td style='{td}color:#6b7280;'>{_fmt(r[9])}</td>"
            f"</tr>"
        )
    th = ("padding:10px 8px;font-size:11px;color:#ffffff;background:#0b3d91;"
          "text-align:center;text-transform:uppercase;letter-spacing:.4px;")
    heads = ["#", "Stock", "Score", "Entry Zone", "Stop Loss", "Target", "RSI", "Vol", "Hist Win", "Hist Median", "n"]
    head_html = "".join(
        f"<th style='{th}{'text-align:left;' if h == 'Stock' else ''}'>{h}</th>" for h in heads)
    return f"""<!DOCTYPE html>
<html><body style="margin:0;padding:0;background:#eef2f7;font-family:Arial,Helvetica,sans-serif;">
<table width="100%" cellpadding="0" cellspacing="0" style="background:#eef2f7;padding:16px 0;"><tr><td align="center">
<table width="760" cellpadding="0" cellspacing="0" style="max-width:760px;width:100%;background:#ffffff;border-radius:10px;overflow:hidden;">
  <tr><td style="background:#0b3d91;padding:26px 22px;text-align:center;">
      <div style="color:#fbbf24;font-size:12px;letter-spacing:2px;font-weight:bold;">DAILY SCREENER REPORT</div>
      <div style="color:#ffffff;font-size:26px;font-weight:bold;margin:6px 0;">NSE Top {len(out)} Stocks Shortlist</div>
      <div style="color:#cbd5e1;font-size:13px;">{d} &nbsp;|&nbsp; Nifty 500 scan</div>
  </td></tr>
  <tr><td style="background:{banner_bg};padding:8px;text-align:center;font-size:12px;color:{banner_fg};font-weight:bold;">
      {banner_text}
  </td></tr>
  <tr><td style="padding:16px 10px;">
    <div style="overflow-x:auto;">
    <table width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse;min-width:640px;">
      <tr>{head_html}</tr>
      {rows}
    </table></div>
  </td></tr>
  <tr><td style="padding:4px 22px 18px;font-size:12px;color:#374151;line-height:1.6;">
      <b>How to use:</b> Enter only inside the entry zone (skip if it gaps up more than 1.5%), place the stop-loss immediately,
      and <b>exit at the close of trading day {horizon} if neither Target nor Stop Loss has been hit</b>.
      Max 15-20% of portfolio per stock. Tap a stock name to open its chart.<br><span style='color:#6b7280;'>{detail}</span>
  </td></tr>
  <tr><td style="background:#f3f4f6;padding:14px 22px;font-size:11px;color:#6b7280;text-align:center;line-height:1.5;">
      Automated screening output for research only. Not investment advice. Past patterns do not guarantee future returns.
      Verify before acting.
  </td></tr>
</table></td></tr></table>
</body></html>"""


def save_to_sheet(out, today):
    """Append today's Top 5 rows to Google Sheet through an Apps Script web app."""
    url, token = os.getenv("SHEET_WEBHOOK_URL"), os.getenv("SHEET_TOKEN")
    if not (url and token):
        print("Sheet webhook not configured, skipping.")
        return

    def clean(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        return v.item() if hasattr(v, "item") else v

    rows = []
    for r in out.itertuples(index=False):
        # Sheet order after Sr. No. (A) :
        # B Date | C Stock | D Industries | E Score | F Entry Zone | G Stop Loss | H Target
        # I RSI | J Volume | K Hist Win | L Hist Median % | M n
        rows.append([today, str(r.sym).replace(".NS", ""), clean(r.sector), clean(r.score),
                     str(r.entry_zone), clean(r.stop_loss), clean(r.target_1),
                     clean(r.rsi), clean(r.vol_ratio),
                     clean(r[7]), clean(r[8]), clean(r[9])])   # r[7]=hist_win%, r[8]=hist_median%, r[9]=n
    resp = requests.post(url, json={"token": token, "rows": rows}, timeout=60)
    print("Sheet response:", resp.text[:200])


def send_email(subject, body, html_body=None):
    u, p, to = (os.getenv(k) for k in ("EMAIL_USER", "EMAIL_APP_PASSWORD", "EMAIL_TO"))
    if not (u and p and to):
        return
    m = MIMEMultipart("alternative")
    m["Subject"], m["From"], m["To"] = subject, u, to
    m.attach(MIMEText(body, "plain"))
    if html_body:
        m.attach(MIMEText(html_body, "html"))
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as s:
        s.login(u, p); s.send_message(m)
    print("Email sent.")


if __name__ == "__main__":
    main()
