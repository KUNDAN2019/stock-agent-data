#!/usr/bin/env python3
"""ML agent for Screener - Stock Screener Agent.

Every evening (GitHub Actions) it
  1. reads the Nifty 500 list, 5 years of daily prices + dividends (Yahoo via yfinance) and yearly results (revenue,
     net profit, EPS) and checks the last day's prices against NSE's own bhavcopy (data/latest.json from fetch_nse.py),
  2. builds ~60 point-in-time features per stock and day (trend, momentum, volume, volatility, candles, relative
     strength vs Nifty and its industry, market breadth, dividends, year-by-year growth – each fact only from the day it
     was public),
  3. labels every stock-day: buying at the next open, did +5% come before -3% within 4 trading days?
  4. trains a LightGBM model walk-forward (train 70% / unseen 30% by date, 5-day gap so no answer leaks),
     picks a probability threshold on the training years only, and checks the unseen days, year by year,
     against a random pick and against a model trained on SHUFFLED answers (which cannot know anything),
  5. writes data/ml_picks.json: status PROVEN / NOT PROVEN, the test numbers and up to 3 picks with reasons.

The Apps Script reads that file. Picks are shown only when the model is PROVEN and a stock clears the tested
probability; otherwise the report says so. Personal research only, not investment advice.

  python ml_agent.py                    real run (needs internet)
  python ml_agent.py --synthetic 7      offline test on random-walk prices (should find nothing)
  python ml_agent.py --synthetic 7 --planted   offline test with a hidden real pattern (should find it)
"""
import argparse
import datetime as dt
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

VERSION = "ml-1.0"
TARGET, STOP, HOLD, COST = 5.0, 3.0, 4, 0.25        # +5% target, -3% stop, 4 trading days, round-trip costs %
MAX_PICKS, MIN_TURNOVER_CR, MIN_PRICE = 3, 10.0, 50.0
EMBARGO = 5                                           # trading days between training and testing (labels look 4 days ahead)
DATA = "data"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"

NAMES = {
    "ret1": "1-day return", "ret3": "3-day return", "ret5": "1-week return", "ret10": "2-week return", "ret20": "1-month return",
    "ret60": "3-month return", "ret120": "6-month return", "ret250": "1-year return", "gap": "today's gap", "body": "candle body",
    "upwick": "upper wick", "lowwick": "lower wick", "closepos": "close near the day's high", "atrp": "daily range (ATR %)",
    "atr_ratio": "range expanding (ATR 5 vs 20)", "vr1": "volume vs 20-day average", "vr5": "5-day volume vs 20-day", "turnover": "traded value",
    "d20": "distance from 20-day EMA", "d50": "distance from 50-day EMA", "d200": "distance from 200-day EMA", "slope20": "20-day EMA rising",
    "slope50": "50-day EMA rising", "rsi": "RSI(14)", "rsi_ch": "RSI change (3 days)", "macd": "MACD histogram", "bbw": "Bollinger width",
    "bbpos": "position in Bollinger band", "hi52": "distance from 52-week high", "lo52": "distance from 52-week low", "dc20": "position in 20-day range",
    "nr7": "narrowest range in 7 days", "inside": "inside bar", "updays": "up days in last 5", "hh3": "3 higher highs", "cph2": "2 closes above previous high",
    "rs21": "relative strength vs Nifty (21 days)", "rs55": "relative strength vs Nifty (55 days)", "rs126": "relative strength vs Nifty (6 months)",
    "beta": "beta vs Nifty", "n_ret5": "Nifty 1-week return", "n_ret20": "Nifty 1-month return", "n_d50": "Nifty vs its 50-day EMA", "n_rsi": "Nifty RSI",
    "breadth": "share of stocks above their 50-day EMA", "ind_rel20": "beating its industry (1 month)", "ind_ret20": "industry 1-month return",
    "rk_ret5": "1-week return rank", "rk_ret20": "1-month return rank", "rk_ret60": "3-month return rank", "rk_vr5": "volume rank", "rk_d50": "trend rank",
    "rk_atrp": "range rank", "divy": "dividend yield (12 months)", "div_days": "days since last dividend", "rev_g": "revenue growth (last year)",
    "ni_g": "net-profit growth (last year)", "eps_g": "EPS growth (last year)", "rev_up": "years of rising revenue", "ni_up": "years of rising profit",
    "eps_up": "years of rising EPS", "ni_pos": "profitable last year", "dow": "day of the week",
}
FEATURES = list(NAMES.keys())


# ----------------------------------------------------------------------------------------------------------- data
def http_get(url, tries=3, timeout=30):
    import requests
    for k in range(tries):
        try:
            r = requests.get(url, headers={"User-Agent": UA, "Accept": "*/*", "Referer": "https://www.nseindia.com/"}, timeout=timeout)
            if r.status_code == 200:
                return r
        except Exception as e:
            print("  ", url, e)
        time.sleep(2 + 3 * k)
    return None


def load_universe():
    """Nifty 500 list (symbol, company, industry). Cached in data/nifty500.csv so a bad day at NSE does not stop the run."""
    path = os.path.join(DATA, "nifty500.csv")
    for url in ("https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
                "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"):
        r = http_get(url)
        if r and b"Symbol" in r.content[:300]:
            with open(path, "wb") as f:
                f.write(r.content)
            break
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df[df["Series"].astype(str).str.strip() == "EQ"] if "Series" in df.columns else df
    return pd.DataFrame({"sym": df["Symbol"].astype(str).str.strip(), "name": df["Company Name"].astype(str).str.strip(),
                         "industry": df["Industry"].astype(str).str.strip()})


def load_prices(symbols):
    """5 years of daily OHLCV + dividends from Yahoo (split/bonus adjusted), in chunks with retries."""
    import yfinance as yf
    out = {}
    tick = [s + ".NS" for s in symbols]
    for i in range(0, len(tick), 80):
        chunk = tick[i:i + 80]
        for k in range(3):
            try:
                raw = yf.download(chunk, period="5y", interval="1d", auto_adjust=True, actions=True, group_by="ticker",
                                  threads=True, progress=False)
                break
            except Exception as e:
                print("  yahoo chunk failed:", e)
                time.sleep(10 * (k + 1))
                raw = None
        if raw is None or raw.empty:
            continue
        for t in chunk:
            try:
                d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"] + (["dividends"] if "dividends" in d.columns.str.lower() else [])]
                d = d.dropna(subset=["open", "high", "low", "close"])
                d = d[(d["close"] > 0) & (d["high"] >= d["low"])]
                if len(d) >= 260:
                    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
                    out[t[:-3]] = d.rename(columns={"open": "o", "high": "h", "low": "l", "close": "c", "volume": "v", "dividends": "div"})
            except Exception:
                pass
        time.sleep(1)
    nif = yf.download("^NSEI", period="5y", interval="1d", auto_adjust=True, progress=False)
    if isinstance(nif.columns, pd.MultiIndex):
        nif.columns = nif.columns.get_level_values(0)
    nif = nif.rename(columns=str.lower).rename(columns={"open": "o", "high": "h", "low": "l", "close": "c", "volume": "v"})
    nif.index = pd.to_datetime(nif.index).tz_localize(None).normalize()
    return out, nif[["o", "h", "l", "c"]].dropna()


def verify_with_nse(prices):
    """Last day's bar vs NSE's own bhavcopy (data/latest.json written by fetch_nse.py). NSE wins; big disagreements are
    dropped. A missing last day (Yahoo late) is filled from NSE."""
    note = {"checked": 0, "fixed": 0, "added": 0, "dropped": [], "date": None}
    try:
        j = json.load(open(os.path.join(DATA, "latest.json")))
    except Exception:
        note["why"] = "no NSE file"
        return note
    day, dl = j.get("date"), j.get("delivery") or {}
    if not day or not dl:
        note["why"] = "NSE file has no prices"
        return note
    note["date"] = day
    ts = pd.Timestamp(day)
    for sym in list(prices):
        n = dl.get(sym)
        if not n or not n.get("c"):
            continue
        d = prices[sym]
        note["checked"] += 1
        if ts in d.index:
            y = d.loc[ts]
            if abs(y["c"] / n["c"] - 1) > 0.10:             # likely a different adjustment or a bad price
                del prices[sym]
                note["dropped"].append(sym)
                continue
            if abs(y["c"] / n["c"] - 1) > 0.002 or abs(y["h"] / n["h"] - 1) > 0.005 or abs(y["l"] / n["l"] - 1) > 0.005:
                d.loc[ts, ["o", "h", "l", "c"]] = [n["o"], n["h"], n["l"], n["c"]]
                note["fixed"] += 1
        elif d.index[-1] < ts and n.get("o"):
            row = pd.DataFrame({"o": [n["o"]], "h": [n["h"]], "l": [n["l"]], "c": [n["c"]], "v": [n.get("v") or 0], "div": [0.0]}, index=[ts])
            prices[sym] = pd.concat([d, row[d.columns.intersection(row.columns)]])
            note["added"] += 1
    return note


def load_fundamentals(symbols, max_new=120):
    """Yearly revenue, net profit and EPS per stock (Yahoo). Cached in data/fundamentals.json; the oldest entries are
    refreshed a batch at a time so one run never hammers the source."""
    path = os.path.join(DATA, "fundamentals.json")
    try:
        cache = json.load(open(path))
    except Exception:
        cache = {}
    have = sum(1 for s in symbols if (cache.get(s) or {}).get("years"))
    if have < 0.8 * len(symbols):
        max_new = len(symbols)                               # first runs: fetch everything once (~5-8 minutes)
    todo = sorted(symbols, key=lambda s: cache.get(s, {}).get("updated", ""))[:max_new]
    try:
        import yfinance as yf
    except Exception:
        todo = []
    today = dt.date.today().isoformat()
    for s in todo:
        if cache.get(s, {}).get("updated", "") >= (dt.date.today() - dt.timedelta(days=6)).isoformat():
            continue
        try:
            inc = yf.Ticker(s + ".NS").income_stmt
            years = []
            if inc is not None and not inc.empty:
                for col in inc.columns:
                    def g(*names):
                        for nm in names:
                            if nm in inc.index and pd.notna(inc.loc[nm, col]):
                                return float(inc.loc[nm, col])
                        return None
                    years.append({"fy_end": pd.Timestamp(col).date().isoformat(), "rev": g("Total Revenue", "Operating Revenue"),
                                  "ni": g("Net Income", "Net Income Common Stockholders"), "eps": g("Diluted EPS", "Basic EPS")})
            cache[s] = {"updated": today, "years": sorted(years, key=lambda y: y["fy_end"])}
        except Exception as e:
            cache[s] = {"updated": today, "years": cache.get(s, {}).get("years", []), "error": str(e)[:80]}
        time.sleep(0.4)
    with open(path, "w") as f:
        json.dump(cache, f, separators=(",", ":"))
    return cache


# ------------------------------------------------------------------------------------------------------- features
def ema(x, n):
    return x.ewm(span=n, adjust=False).mean()


def rsi(c, n=14):
    d = c.diff()
    up, dn = d.clip(lower=0), (-d).clip(lower=0)
    rs = up.ewm(alpha=1 / n, adjust=False).mean() / dn.ewm(alpha=1 / n, adjust=False).mean().replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def atr(d, n):
    tr = pd.concat([d["h"] - d["l"], (d["h"] - d["c"].shift()).abs(), (d["l"] - d["c"].shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def label_stock(d):
    """Buy at the next open; +5% before -3% within 4 trading days? (same-day both: green day low first, red day high first;
    gaps through a level fill at the open). Returns (y, net % after costs); NaN where the future is not known yet."""
    o, h, l, c = (d[k].to_numpy(float) for k in ("o", "h", "l", "c"))
    n = len(o)
    y = np.full(n, np.nan)
    net = np.full(n, np.nan)
    for t in range(n - HOLD):
        e = o[t + 1]
        if not e > 0:
            continue
        tg, sp = e * (1 + TARGET / 100), e * (1 - STOP / 100)
        res = None
        for k in range(1, HOLD + 1):
            i = t + k
            if k > 1 and o[i] >= tg:
                res = (1, o[i] / e - 1)
                break
            if k > 1 and o[i] <= sp:
                res = (0, o[i] / e - 1)
                break
            hit_t, hit_s = h[i] >= tg, l[i] <= sp
            if hit_t and hit_s:
                res = (0, -STOP / 100) if c[i] >= o[i] else (1, TARGET / 100)
                break
            if hit_t:
                res = (1, TARGET / 100)
                break
            if hit_s:
                res = (0, -STOP / 100)
                break
        if res is None:
            res = (0, c[t + HOLD] / e - 1)
        y[t], net[t] = res[0], res[1] * 100 - COST
    return y, net


def fund_features(dates, years):
    """Point-in-time yearly results: a year's numbers count only 60 days after its year-end (when Indian companies must
    have published them)."""
    out = {k: np.full(len(dates), np.nan) for k in ("rev_g", "ni_g", "eps_g", "rev_up", "ni_up", "eps_up", "ni_pos", "fy_pairs")}
    if not years:
        return out
    ys = sorted(years, key=lambda y: y["fy_end"])
    avail = np.array([np.datetime64(pd.Timestamp(y["fy_end"]) + pd.Timedelta(days=60)) for y in ys])
    idx = np.searchsorted(avail, dates.to_numpy(dtype="datetime64[ns]"), side="right") - 1      # latest year public on each date
    for j in range(len(ys)):
        m = idx == j
        if not m.any():
            continue
        def growth(key):
            a, b = ys[j].get(key), ys[j - 1].get(key) if j >= 1 else None
            return (a / abs(b) - 1) if a is not None and b not in (None, 0) else np.nan
        def ups(key):
            k, cnt, any_ = j, 0, False
            while k >= 1 and ys[k].get(key) is not None and ys[k - 1].get(key) is not None:
                any_ = True
                if ys[k][key] > ys[k - 1][key]:
                    cnt += 1
                    k -= 1
                else:
                    break
            return cnt if any_ else np.nan
        for key, name in (("rev", "rev"), ("ni", "ni"), ("eps", "eps")):
            out[name + "_g"][m] = growth(key)
            out[name + "_up"][m] = ups(key)
        out["ni_pos"][m] = 1.0 if (ys[j].get("ni") or 0) > 0 else 0.0
        out["fy_pairs"][m] = min(3, j)                     # how many year-on-year comparisons were public (not a model input)
    return out


def build(prices, nifty, universe, funds):
    ind = dict(zip(universe["sym"], universe["industry"]))
    nc = nifty["c"]
    nfe = pd.DataFrame({"n_ret5": nc.pct_change(5), "n_ret20": nc.pct_change(20), "n_d50": nc / ema(nc, 50) - 1, "n_rsi": rsi(nc)})
    frames = []
    for sym, d in prices.items():
        d = d.copy()
        c, o, h, l, v = d["c"], d["o"], d["h"], d["l"], d["v"].astype(float)
        a14, a5, a20 = atr(d, 14), atr(d, 5), atr(d, 20)
        e20, e50, e200 = ema(c, 20), ema(c, 50), ema(c, 200)
        v20 = v.rolling(20).mean()
        r = rsi(c)
        mac = ema(c, 12) - ema(c, 26)
        sma20, sd20 = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
        rng = (h - l).replace(0, np.nan)
        f = pd.DataFrame(index=d.index)
        for n in (1, 3, 5, 10, 20, 60, 120, 250):
            f["ret%d" % n] = c.pct_change(n)
        f["gap"] = o / c.shift() - 1
        f["body"] = (c - o) / a14
        f["upwick"] = (h - np.maximum(c, o)) / a14
        f["lowwick"] = (np.minimum(c, o) - l) / a14
        f["closepos"] = (c - l) / rng
        f["atrp"] = a14 / c
        f["atr_ratio"] = a5 / a20
        f["vr1"] = v / v20
        f["vr5"] = v.rolling(5).mean() / v20
        f["turnover"] = np.log1p(c * v20 / 1e7)
        f["d20"], f["d50"], f["d200"] = c / e20 - 1, c / e50 - 1, c / e200 - 1
        f["slope20"], f["slope50"] = e20 / e20.shift(5) - 1, e50 / e50.shift(10) - 1
        f["rsi"], f["rsi_ch"] = r, r - r.shift(3)
        f["macd"] = (mac - ema(mac, 9)) / c
        f["bbw"] = 4 * sd20 / sma20
        f["bbpos"] = (c - (sma20 - 2 * sd20)) / (4 * sd20).replace(0, np.nan)
        f["hi52"] = c / h.rolling(250, min_periods=120).max() - 1
        f["lo52"] = c / l.rolling(250, min_periods=120).min() - 1
        f["dc20"] = (c - l.rolling(20).min()) / (h.rolling(20).max() - l.rolling(20).min()).replace(0, np.nan)
        f["nr7"] = ((h - l) <= (h - l).rolling(7).min()).astype(float)
        f["inside"] = ((h <= h.shift()) & (l >= l.shift())).astype(float)
        f["updays"] = (c.diff() > 0).astype(float).rolling(5).sum()
        f["hh3"] = ((h > h.shift()) & (h.shift() > h.shift(2)) & (h.shift(2) > h.shift(3))).astype(float)
        f["cph2"] = ((c > h.shift()) & (c.shift() > h.shift(2))).astype(float)
        ncs = nc.reindex(d.index).ffill()
        for n, k in ((21, "rs21"), (55, "rs55"), (126, "rs126")):
            f[k] = (c / c.shift(n)) / (ncs / ncs.shift(n)) - 1
        sr, nr_ = c.pct_change(), ncs.pct_change()
        f["beta"] = sr.rolling(250, min_periods=120).cov(nr_) / nr_.rolling(250, min_periods=120).var()
        f = f.join(nfe, how="left")
        if "div" in d.columns:
            dv = d["div"].fillna(0)
            f["divy"] = dv.rolling(250, min_periods=1).sum() / c
            last = pd.Series(np.where(dv > 0, np.arange(len(dv)), np.nan), index=d.index).ffill()
            f["div_days"] = np.minimum(400, np.arange(len(dv)) - last.to_numpy())
        else:
            f["divy"], f["div_days"] = np.nan, np.nan
        for k, arr in fund_features(d.index, (funds.get(sym) or {}).get("years")).items():
            f[k] = arr
        f["dow"] = d.index.dayofweek.astype(float)
        y, net = label_stock(d)
        f["y"], f["net"] = y, net
        f["sym"], f["ind"] = sym, ind.get(sym, "")
        f["close"], f["turn_cr"] = c, c * v20 / 1e7
        f["above50"] = (c > e50).astype(float)
        f = f.iloc[210:]                                        # 200-day EMA warmed up
        frames.append(f)
    X = pd.concat(frames)
    X.index.name = "date"
    X = X.reset_index()
    X["breadth"] = X.groupby("date")["above50"].transform("mean")
    X["ind_ret20"] = X.groupby(["date", "ind"])["ret20"].transform("median")
    X["ind_rel20"] = X["ret20"] - X["ind_ret20"]
    for k, src in (("rk_ret5", "ret5"), ("rk_ret20", "ret20"), ("rk_ret60", "ret60"), ("rk_vr5", "vr5"), ("rk_d50", "d50"), ("rk_atrp", "atrp")):
        X[k] = X.groupby("date")[src].rank(pct=True)
    X = X.replace([np.inf, -np.inf], np.nan)
    X[FEATURES] = X[FEATURES].astype("float32")
    return X


# ---------------------------------------------------------------------------------------------- model + testing
def lgb_fit(X, y, Xv=None, yv=None, rounds=None, seed=1, obj="regression"):
    """obj = regression: predicts the expected net % of the trade (used to choose picks – a high chance of +5% alone just
    favours jumpy stocks that also hit the stop more often); obj = binary: the chance that +5% comes first (shown in the report)."""
    import lightgbm as lgb
    params = dict(objective=obj, learning_rate=0.03, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.7,
                  bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=seed, num_threads=2)
    dtr = lgb.Dataset(X, label=y)
    if Xv is not None:
        m = lgb.train(params, dtr, num_boost_round=800, valid_sets=[lgb.Dataset(Xv, label=yv)],
                      callbacks=[lgb.early_stopping(60, verbose=False)])
        return m, max(30, m.best_iteration or 100)
    return lgb.train(params, dtr, num_boost_round=rounds), rounds


def eligible(df):
    return (df["turn_cr"] >= MIN_TURNOVER_CR) & (df["close"] >= MIN_PRICE)


def growth_ok(df):
    """Revenue AND net profit higher every year for the last 3 years (or every year we can see, at least 2, when fewer
    years of results were public on that date)."""
    need = df["fy_pairs"].clip(upper=3)
    return (need >= 2) & (df["rev_up"] >= need) & (df["ni_up"] >= need)


def simulate(df, prob, thr, maxp=MAX_PICKS, hold=HOLD):
    """The daily rule: up to 3 stocks with probability >= thr, best first, no repeat of a stock still being held."""
    d = df.assign(p=prob)
    d = d[d["p"] >= thr].sort_values(["date", "p"], ascending=[True, False])
    dates = sorted(df["date"].unique())
    pos = {x: i for i, x in enumerate(dates)}
    last, rows = {}, []
    for day, g in d.groupby("date", sort=True):
        taken = 0
        for _, r in g.iterrows():
            if taken >= maxp:
                break
            if r["sym"] in last and pos[day] - last[r["sym"]] <= hold:
                continue
            rows.append(r)
            last[r["sym"]] = pos[day]
            taken += 1
    return pd.DataFrame(rows)


def stats(p):
    if p is None or len(p) == 0:
        return {"n": 0}
    net = p["net"].to_numpy(float)
    pos, neg = net[net > 0].sum(), -net[net < 0].sum()
    sd = net.std(ddof=1) if len(net) > 1 else 0
    return {"n": int(len(net)), "hit": round(100 * float(p["y"].mean()), 1), "avg": round(float(net.mean()), 2),
            "pf": round(float(pos / neg), 2) if neg > 0 else None, "t": round(float(net.mean() / (sd / math.sqrt(len(net)))), 2) if sd > 0 else None,
            "days": int(p["date"].nunique())}


def week_z(picks, pool):
    """Week by week: picks minus every eligible stock-day of the same week; z = mean / standard error."""
    if picks is None or len(picks) == 0:
        return None
    wk = lambda s: pd.to_datetime(s).dt.to_period("W").astype(str)
    a = picks.assign(w=wk(picks["date"])).groupby("w")["net"].mean()
    b = pool.assign(w=wk(pool["date"])).groupby("w")["net"].mean()
    d = (a - b.reindex(a.index)).dropna()
    if len(d) < 8 or d.std(ddof=1) == 0:
        return None
    return round(float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))), 2)


def rank_ic(df, pred):
    """Average same-day rank correlation between the model's expected return and what really happened (0 = no skill)."""
    d = df[["date", "net"]].assign(p=pred)
    ics = d.groupby("date").apply(lambda g: g["p"].rank().corr(g["net"].rank()) if len(g) >= 10 else np.nan).dropna()
    return round(float(ics.mean()), 4) if len(ics) else None


def choose_threshold(val, pv):
    """On the training years only: which probability bar gave the best average trade (with enough picks)?"""
    best = None
    for q in (0.9, 0.95, 0.97, 0.98, 0.99, 0.995):
        thr = float(np.quantile(pv, q))
        p = simulate(val, pv, thr)
        if len(p) < 40:
            continue
        sc = p["net"].mean() * len(p) / (len(p) + 30)          # shrink small samples
        if best is None or sc > best[0]:
            best = (sc, thr, q, len(p))
    return (best[1], best[2]) if best else (float(np.quantile(pv, 0.99)), 0.99)


def evaluate(X, seed=1, shuffle=False, rounds_hint=None):
    """Walk-forward: train (with an inner validation for rounds + threshold) -> one look at the unseen 30%."""
    L = X[X["y"].notna() & eligible(X)].copy()
    if shuffle:                                               # answers mixed between stocks of the same day: nothing to learn
        rng = np.random.default_rng(seed + 99)
        L[["y", "net"]] = L.groupby("date")[["y", "net"]].transform(lambda s: s.to_numpy()[rng.permutation(len(s))])
    dates = np.array(sorted(L["date"].unique()), dtype="datetime64[ns]")
    cut = dates[int(len(dates) * 0.7)]
    tr_dates = dates[dates < cut][:-EMBARGO]
    vcut = tr_dates[int(len(tr_dates) * 0.8)]
    fit_d, val_d = tr_dates[tr_dates < vcut][:-EMBARGO], tr_dates[tr_dates >= vcut]
    A, V, T = L[L["date"].isin(fit_d)], L[L["date"].isin(val_d)], L[L["date"] >= cut]
    m, rounds = lgb_fit(A[FEATURES], A["net"], V[FEATURES], V["net"], seed=seed)
    pv = m.predict(V[FEATURES])
    thr, q = choose_threshold(V, pv)
    TR = L[L["date"].isin(tr_dates)]
    m2, _ = lgb_fit(TR[FEATURES], TR["net"], rounds=int(rounds * 1.1), seed=seed)
    pt = m2.predict(T[FEATURES])
    picks = simulate(T, pt, thr)
    gp = simulate(T[growth_ok(T)], pt[growth_ok(T).to_numpy()], thr) if growth_ok(T).sum() > 200 else None
    rnd = []
    rg = np.random.default_rng(seed)
    for _ in range(20):                                       # a random 3 per day, same days, for comparison
        idx = T.groupby("date").apply(lambda g: g.sample(min(MAX_PICKS, len(g)), random_state=int(rg.integers(1e9))).index).explode()
        rnd.append(T.loc[idx.astype(int), "net"].mean())
    out = {"cut": str(pd.Timestamp(cut).date()), "rounds": rounds, "thr": round(thr, 4), "q": q,
           "test": stats(picks), "pool": stats(T), "random3_avg": round(float(np.mean(rnd)), 2), "ic": rank_ic(T, pt),
           "zweek": week_z(picks, T), "growth": stats(gp) if gp is not None else None}
    # year by year (train on everything before the year, test on the year, same threshold rule)
    years = []
    for yr in sorted(set(pd.to_datetime(L["date"]).dt.year)):
        start = np.datetime64("%d-01-01" % yr, "ns")
        before = dates[dates < start][:-EMBARGO]
        yrd = dates[(dates >= start) & (dates < np.datetime64("%d-01-01" % (yr + 1), "ns"))]
        if len(before) < 250 or len(yrd) < 40:
            continue
        B, Y = L[L["date"].isin(before)], L[L["date"].isin(yrd)]
        mb, _ = lgb_fit(B[FEATURES], B["net"], rounds=rounds, seed=seed)
        py = mb.predict(Y[FEATURES])
        s = stats(simulate(Y, py, thr))
        s.update({"year": yr, "pool_avg": round(float(Y["net"].mean()), 2)})
        years.append(s)
    out["years"] = years
    return out, L


def gate(ev, ctl):
    """PROVEN only if the unseen days say so – and the shuffled-answer model does not 'pass' the same test."""
    t, why = ev["test"], []
    if t.get("n", 0) < 50:
        why.append("only %d picks on the unseen days (needs 50)" % t.get("n", 0))
    else:
        if not t["avg"] > 0:
            why.append("picks lost money on the unseen days (%+.2f%% per trade)" % t["avg"])
        if not t["avg"] >= ev["random3_avg"] + 0.2:
            why.append("not 0.2%%+ better than a random pick (%+.2f%% vs %+.2f%%)" % (t["avg"], ev["random3_avg"]))
        if not (t.get("t") or 0) >= 1.5:
            why.append("could be luck (t = %s, needs 1.5+)" % t.get("t"))
        if not (ev.get("zweek") or 0) >= 1.0:
            why.append("not better week by week (z = %s, needs 1+)" % ev.get("zweek"))
        if not (ev.get("ic") or 0) >= 0.02:
            why.append("its ranking barely beats chance (same-day rank correlation %s, needs 0.02+)" % ev.get("ic"))
        ys = [y for y in ev["years"] if y.get("n", 0) >= 15]
        if len(ys) >= 2 and sum(1 for y in ys if y["avg"] > 0) < math.ceil(len(ys) / 2):
            why.append("profitable in only %d of %d years" % (sum(1 for y in ys if y["avg"] > 0), len(ys)))
    if ctl is not None and t.get("n", 0) >= 50:
        # The shuffled-answer model cannot know which STOCK will do well, but it can still catch the market's drift or good
        # days. So it is the luck-plus-market benchmark: the real model must beat it clearly.
        ct = ctl["test"]
        if ct.get("n", 0) and not t["avg"] >= ct["avg"] + 0.2:
            why.append("not 0.2%%+ better than a model trained on SHUFFLED answers (%+.2f%% vs %+.2f%%) – no real stock-picking skill" % (t["avg"], ct.get("avg", 0)))
    return (len(why) == 0), why


def reasons(model, rows, k=3):
    contrib = model.predict(rows[FEATURES], pred_contrib=True)[:, :-1]
    out = []
    for i in range(len(rows)):
        top = np.argsort(-contrib[i])[:k]
        out.append([NAMES[FEATURES[j]] for j in top if contrib[i][j] > 0])
    return out


def upcoming_events(day):
    """Results / board meetings and corporate actions in the next week (NSE, from data/latest.json)."""
    ev = {}
    try:
        j = json.load(open(os.path.join(DATA, "latest.json")))
        for e in j.get("events") or []:
            dd = e.get("date", "")
            if day < dd <= (pd.Timestamp(day) + pd.Timedelta(days=7)).date().isoformat():
                ev.setdefault(e.get("symbol", ""), []).append(dd + " " + (e.get("purpose") or "")[:60])
    except Exception:
        pass
    return ev


# ------------------------------------------------------------------------------------------------------ synthetic
def synthetic(seed, planted, n_stocks=150, n_days=1250):
    """Random-walk prices (and optionally one hidden pattern) to test the whole pipeline offline."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-12-01", periods=n_days)
    nif_r = rng.normal(0.0003, 0.009, n_days)
    nif = pd.DataFrame({"c": 18000 * np.exp(np.cumsum(nif_r))}, index=days)
    nif["o"] = nif["c"].shift().fillna(nif["c"]) * (1 + rng.normal(0, 0.002, n_days))
    nif["h"], nif["l"] = nif[["o", "c"]].max(axis=1) * 1.004, nif[["o", "c"]].min(axis=1) * 0.996
    prices, funds, uni = {}, {}, []
    for s in range(n_stocks):
        sym = "SYN%03d" % s
        vol = rng.uniform(0.012, 0.028)
        r = rng.normal(0, vol, n_days) + 0.8 * nif_r * rng.uniform(0.5, 1.5)
        v = np.exp(rng.normal(13, 0.4, n_days))
        if planted:                                            # volume spike + strong close today -> drift up for 4 days
            spike = rng.random(n_days) < 0.04
            v[spike] *= 3.5
            for t in np.where(spike)[0]:
                if t + 5 < n_days:
                    r[t] = abs(r[t]) + vol                     # strong up day
                    r[t + 1:t + 5] += 0.018
        c = 300 * np.exp(np.cumsum(r))
        o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, vol / 4, n_days))
        h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, vol / 2, n_days)))
        l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, vol / 2, n_days)))
        if planted:
            sp = v > np.exp(13) * 2.5
            h[sp] = c[sp] * 1.002                              # strong close near the high
        prices[sym] = pd.DataFrame({"o": o, "h": h, "l": l, "c": c, "v": v, "div": 0.0}, index=days)
        base, grower = rng.uniform(500, 5000), s % 2 == 0          # half the stocks grow every year, half are bumpy
        rev = base * np.cumprod(1 + (np.abs(rng.normal(0.1, 0.05, 6)) if grower else rng.normal(0.05, 0.15, 6)))
        ni = rev * 0.1 * np.cumprod(1 + (np.abs(rng.normal(0.1, 0.05, 6)) if grower else rng.normal(0.0, 0.2, 6)))
        funds[sym] = {"years": [{"fy_end": "%d-03-31" % y, "rev": float(rev[k]), "ni": float(ni[k]), "eps": None} for k, y in enumerate(range(2021, 2027))]}
        uni.append({"sym": sym, "name": "Synthetic %d" % s, "industry": "IND%d" % (s % 8)})
    return prices, nif[["o", "h", "l", "c"]], pd.DataFrame(uni), funds


# ----------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=int, default=None)
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--out", default=os.path.join(DATA, "ml_picks.json"))
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(DATA, exist_ok=True)
    rep = {"version": VERSION, "generated_at": dt.datetime.now(IST).isoformat(timespec="seconds"), "status": "NOT PROVEN", "why": [],
           "rules": {"entry": "next open", "target_pct": TARGET, "stop_pct": STOP, "hold_days": HOLD, "cost_pct": COST, "max_picks": MAX_PICKS},
           "picks": [], "watch": []}
    try:
        if a.synthetic is not None:
            prices, nifty, uni, funds = synthetic(a.synthetic, a.planted)
            nse = {"why": "synthetic"}
        else:
            uni = load_universe()
            print("universe", len(uni))
            prices, nifty = load_prices(list(uni["sym"]))
            print("prices", len(prices), "stocks")
            nse = verify_with_nse(prices)
            funds = load_fundamentals(list(prices))
        rep["data"] = {"stocks": len(prices), "universe": int(len(uni)), "nse_check": nse,
                       "fundamentals": int(sum(1 for s in prices if (funds.get(s) or {}).get("years")))}
        if len(prices) < 100:
            rep["status"], rep["why"] = "DATA PROBLEM", ["only %d stocks had usable prices" % len(prices)]
            raise SystemExit
        X = build(prices, nifty, uni, funds)
        print("rows", len(X), "features", len(FEATURES), "%.0fs" % (time.time() - t0))
        ev, L = evaluate(X, seed=1)
        print("unseen", ev["test"], "random3", ev["random3_avg"], "ic", ev["ic"], "z", ev["zweek"], "%.0fs" % (time.time() - t0))
        ctl, _ = evaluate(X, seed=1, shuffle=True)
        print("shuffled-answer control", ctl["test"], "%.0fs" % (time.time() - t0))
        ok, why = gate(ev, ctl)
        rep.update({"status": "PROVEN" if ok else "NOT PROVEN", "why": why, "test": ev,
                    "control": {"test": ctl["test"], "random3_avg": ctl["random3_avg"], "ic": ctl["ic"]}})
        # final model on all labelled days -> today's candidates
        m, _ = lgb_fit(L[FEATURES], L["net"], rounds=int(ev["rounds"] * 1.2), seed=1)
        mb, _ = lgb_fit(L[FEATURES], L["y"], rounds=int(ev["rounds"] * 1.2), seed=1, obj="binary")
        last = X["date"].max()
        today = X[(X["date"] == last) & eligible(X)].copy()
        today["p"] = m.predict(today[FEATURES])
        today["pwin"] = mb.predict(today[FEATURES])
        today = today.sort_values("p", ascending=False)
        rep["date"] = str(pd.Timestamp(last).date())
        ev_up = upcoming_events(rep["date"])
        today["growth"] = growth_ok(today)
        today["event"] = today["sym"].map(lambda s: "; ".join(ev_up.get(s, [])))
        def row(r, why_):
            g = (funds.get(r["sym"]) or {}).get("years") or []
            return {"sym": r["sym"], "name": uni.set_index("sym")["name"].get(r["sym"], r["sym"]), "industry": r["ind"], "exp_net": round(float(r["p"]), 2), "chance_5pct": round(100 * float(r["pwin"]), 1),
                    "close": round(float(r["close"]), 2), "growth": bool(r["growth"]), "event": r["event"], "reasons": why_,
                    "revenue": [y.get("rev") for y in g[-4:]], "profit": [y.get("ni") for y in g[-4:]], "years": [y["fy_end"][:4] for y in g[-4:]],
                    "rsi": round(float(r["rsi"]), 1) if pd.notna(r["rsi"]) else None, "ret5": round(100 * float(r["ret5"]), 2) if pd.notna(r["ret5"]) else None}
        top = today.head(10)
        why10 = reasons(m, top)
        rep["watch"] = [row(r, why10[i]) for i, (_, r) in enumerate(top.iterrows())]
        sel = today[(today["p"] >= ev["thr"]) & today["growth"] & (today["event"] == "")].head(MAX_PICKS)
        rep["skipped"] = [{"sym": r["sym"], "why": "results / board meeting this week: " + r["event"] if r["event"] else "revenue and profit not rising every year"}
                          for _, r in today[(today["p"] >= ev["thr"]) & ~(today["growth"] & (today["event"] == ""))].head(6).iterrows()]
        if rep["status"] == "PROVEN" and len(sel):
            ws = reasons(m, sel)
            rep["picks"] = [row(r, ws[i]) for i, (_, r) in enumerate(sel.iterrows())]
        rep["threshold"] = ev["thr"]
        imp = m.feature_importance("gain")
        rep["top_features"] = [NAMES[FEATURES[j]] for j in np.argsort(-imp)[:10]]
    except SystemExit:
        pass
    except Exception as e:
        import traceback
        traceback.print_exc()
        rep["status"], rep["why"] = "ERROR", rep["why"] + ["%s: %s" % (type(e).__name__, str(e)[:200])]
    rep["seconds"] = round(time.time() - t0)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("status", rep["status"], "|", "; ".join(rep["why"]), "| picks", [p["sym"] for p in rep["picks"]], "| %ds" % rep["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
