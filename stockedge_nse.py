"""
NSE bridge for StockEdge - Intraday Stock Screener and AI (its own files; the other screener in this
repo uses fetch_nse.py / data/latest.json and is not touched by this script).

Runs on GitHub Actions every weekday evening. Downloads NSE's public end-of-day files
(F&O bhavcopy, delivery bhavcopy, participant-wise open interest) and the NSE event
calendar, computes the same summaries the Google Sheet script uses, and writes
data/latest.json. The Google Sheet reads that file (Google's servers cannot reach NSE).

Logic mirrors the Apps Script functions parseFO_, optionMetrics_, classifyBuildup_,
parseDelivery_, parseParticipant_ and breadthOf_ (tests check they give identical results).
"""
import csv
import datetime as dt
import io
import json
import math
import os
import re
import sys
import time
import zipfile

import requests

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
HEAD = {"User-Agent": UA, "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9", "Referer": "https://www.nseindia.com/"}
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "stockedge_latest.json")
HIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "stockedge_history.json")
HIST_OLD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "history.json")   # earlier StockEdge history, used once to start
HIST_DAYS = 260          # trading days kept in history.json
BACKFILL_DAYS = 125      # weekdays looked back to fill gaps in the history (about 6 months)
BACKFILL_PER_RUN = 30    # most past days downloaded in one run
START = time.time()


def num(x):
    try:
        v = float(str(x).strip())
        return v if math.isfinite(v) else 0.0
    except Exception:
        return 0.0


def r4(v):
    return None if v is None else round(v, 4)


# ---------------------------------------------------------------- F&O
def classify_buildup(px, oi):
    if abs(px) < 0.15 or abs(oi) < 0.75:
        return "Neutral"
    if px > 0 and oi > 0:
        return "Long Buildup"
    if px < 0 and oi > 0:
        return "Short Buildup"
    if px < 0 and oi < 0:
        return "Long Unwinding"
    return "Short Covering"


def days_to(xp, day):
    return round((dt.date.fromisoformat(xp) - dt.date.fromisoformat(day)).days)


def _ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _npdf(x):
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def greeks_summary(chain, spot, iv_pct, days, rate=0.065):
    """Black-Scholes delta and gamma for every strike (one volatility for the chain: the ATM IV).
    gexN   = net gamma of open interest, calls minus puts, scaled to -1..+1
             (negative: put gamma dominates near the price; such days tend to run further)
    dwBias = fresh OI weighted by delta: (put writing - call writing) / total, -1..+1
             (positive: more fresh put writing in delta terms = support building)"""
    if not iv_pct or not spot or spot <= 0:
        return None, None
    sig = min(1.5, max(0.05, iv_pct / 100))
    T = max(1, days) / 365
    sq = sig * math.sqrt(T)
    g_num = g_den = dc = dp = 0.0
    for r in chain:
        K = r["k"]
        if K <= 0:
            continue
        d1 = (math.log(spot / K) + (rate + sig * sig / 2) * T) / sq
        gam = _npdf(d1) / (spot * sq)
        g_num += gam * (r["ceOi"] - r["peOi"])
        g_den += gam * (r["ceOi"] + r["peOi"])
        dcall = _ncdf(d1)
        dc += r["ceD"] * dcall
        dp += r["peD"] * (1 - dcall)
    gex = g_num / g_den if g_den > 0 else None
    tot = abs(dc) + abs(dp)
    dw = (dp - dc) / tot if tot > 0 else None
    return gex, dw


def option_metrics(sym, o, day):
    spot = o["und"]
    xps = sorted(o["xps"].keys())
    if not spot or not xps:
        return None
    xp = xps[0]
    for x in xps:
        if days_to(x, day) >= 2:
            xp = x
            break
    chain = sorted(o["xps"][xp].values(), key=lambda r: r["k"])
    if len(chain) < 3:
        return None
    ce_oi = sum(r["ceOi"] for r in chain); pe_oi = sum(r["peOi"] for r in chain)
    ce_d = sum(r["ceD"] for r in chain); pe_d = sum(r["peD"] for r in chain)
    if not ce_oi or not pe_oi:
        return None
    pcr = pe_oi / ce_oi
    pcr_prev = (pe_oi - pe_d) / (ce_oi - ce_d) if (ce_oi - ce_d) > 0 else None
    max_pain, best = None, math.inf
    for t in chain:
        pay = 0.0
        for r in chain:
            if t["k"] > r["k"]:
                pay += r["ceOi"] * (t["k"] - r["k"])
            if r["k"] > t["k"]:
                pay += r["peOi"] * (r["k"] - t["k"])
        if pay < best:
            best, max_pain = pay, t["k"]

    def pick(lst, key):
        b = None
        for r in lst:
            if r[key] > 0 and (b is None or r[key] > b[key]):
                b = r
        return b

    above = [r for r in chain if r["k"] >= spot]
    below = [r for r in chain if r["k"] <= spot]
    cw = pick(above or chain, "ceOi"); pw = pick(below or chain, "peOi")
    fc = pick(chain, "ceD"); fp = pick(chain, "peD")
    atm = chain[0]
    for r in chain:
        if abs(r["k"] - spot) < abs(atm["k"] - spot):
            atm = r
    days = max(1, days_to(xp, day))
    straddle = atm["ce"] + atm["pe"] if atm["ce"] > 0 and atm["pe"] > 0 else None
    exp_move = straddle / spot * 100 if straddle else None
    iv = straddle / (0.8 * spot * math.sqrt(days / 365)) * 100 if straddle else None
    gex_n, dw_bias = greeks_summary(chain, spot, iv, days)
    room = (cw["k"] / spot - 1) * 100 if cw else None
    support = (spot / pw["k"] - 1) * 100 if pw else None
    v = 0
    if pcr >= 1: v += 1
    elif pcr < 0.7: v -= 1
    if pe_d > ce_d: v += 1
    elif ce_d > pe_d: v -= 1
    if room is not None:
        if room >= 3: v += 1
        elif room < 1: v -= 1
    return {
        "sym": sym, "type": o["type"], "spot": spot, "xp": xp, "days": days, "pcr": r4(pcr),
        "pcrChg": r4(pcr - pcr_prev) if pcr_prev is not None else None, "maxPain": max_pain,
        "putWall": pw["k"] if pw else None, "callWall": cw["k"] if cw else None, "roomPct": r4(room), "supportPct": r4(support),
        "freshPut": fp["k"] if fp else None, "freshCall": fc["k"] if fc else None, "putChg": pe_d, "callChg": ce_d,
        "straddle": r4(straddle), "expMove": r4(exp_move), "iv": r4(iv), "gexN": r4(gex_n), "dwBias": r4(dw_bias),
        "view": "Bullish" if v >= 2 else ("Bearish" if v <= -2 else "Neutral"),
    }


def parse_fo(text, day):
    lines = text.splitlines()
    hdr = [s.strip() for s in lines[0].split(",")]
    ix = lambda n: hdr.index(n) if n in hdr else -1
    I = {k: ix(v) for k, v in dict(tp="FinInstrmTp", sym="TckrSymb", xp="XpryDt", cls="ClsPric", prev="PrvsClsgPric", oi="OpnIntrst",
                                      doi="ChngInOpnIntrst", vol="TtlTradgVol", k="StrkPric", ot="OptnTp", und="UndrlygPric", sttl="SttlmPric").items()}
    if min(I["tp"], I["sym"], I["oi"], I["doi"], I["cls"]) < 0:
        return None
    agg, opt = {}, {}
    for ln in lines[1:]:
        if ",STF," not in ln and ",IDF," not in ln and ",STO," not in ln and ",IDO," not in ln:
            continue
        c = ln.split(",")
        tp, s, xp = c[I["tp"]], c[I["sym"]], c[I["xp"]]
        oi, doi, vol = num(c[I["oi"]]), num(c[I["doi"]]), num(c[I["vol"]])
        if tp in ("STF", "IDF"):
            a = agg.setdefault(s, {"type": "INDEX" if tp == "IDF" else "STOCK", "oi": 0.0, "doi": 0.0, "vol": 0.0, "xp": None, "cls": 0.0, "prev": 0.0, "und": 0.0, "byXp": {}})
            a["oi"] += oi; a["doi"] += doi; a["vol"] += vol
            a["byXp"][xp] = a["byXp"].get(xp, 0.0) + oi
            if a["xp"] is None or xp < a["xp"]:
                a["xp"] = xp; a["cls"] = num(c[I["cls"]]); a["prev"] = num(c[I["prev"]]); a["und"] = num(c[I["und"]]) if I["und"] >= 0 else 0.0
        elif tp in ("STO", "IDO") and I["k"] >= 0 and I["ot"] >= 0:
            o = opt.setdefault(s, {"type": "INDEX" if tp == "IDO" else "STOCK", "und": 0.0, "xps": {}})
            chain = o["xps"].setdefault(xp, {})
            strike = num(c[I["k"]])
            if not strike:
                continue
            r = chain.setdefault(strike, {"k": strike, "ceOi": 0.0, "peOi": 0.0, "ceD": 0.0, "peD": 0.0, "ce": 0.0, "pe": 0.0})
            cls = num(c[I["cls"]]); st = num(c[I["sttl"]]) if I["sttl"] >= 0 else 0.0
            px = cls if (cls > 0 and vol > 0) else (st or cls)
            if c[I["ot"]] == "CE":
                r["ceOi"] += oi; r["ceD"] += doi; r["ce"] = px
            elif c[I["ot"]] == "PE":
                r["peOi"] += oi; r["peD"] += doi; r["pe"] = px
            u = num(c[I["und"]]) if I["und"] >= 0 else 0.0
            if u > 0:
                o["und"] = u
    rows = []
    for s, a in agg.items():
        prev_oi = a["oi"] - a["doi"]
        oi_chg = a["doi"] / prev_oi * 100 if prev_oi > 0 else 0.0
        px_chg = (a["cls"] / a["prev"] - 1) * 100 if a["prev"] > 0 else 0.0
        und = a["und"] or (opt.get(s, {}).get("und") or 0.0)
        rows.append({"sym": s, "type": a["type"], "cls": a["cls"], "pxChg": r4(px_chg), "oi": a["oi"], "oiChg": r4(oi_chg), "vol": a["vol"],
                     "buildup": classify_buildup(px_chg, oi_chg), "premium": r4((a["cls"] / und - 1) * 100) if und > 0 else None,
                     "rollover": r4((a["oi"] - a["byXp"].get(a["xp"], 0.0)) / a["oi"] * 100) if a["oi"] > 0 else None})
    options = [m for m in (option_metrics(s, o, day) for s, o in opt.items()) if m]
    return {"date": day, "rows": rows, "options": options} if rows else None


# ---------------------------------------------------------------- delivery, FII, breadth
def parse_delivery(text):
    lines = text.splitlines()
    hdr = [s.strip() for s in lines[0].split(",")]
    I = {k: (hdr.index(k) if k in hdr else -1) for k in ["SYMBOL", "SERIES", "PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE", "TTL_TRD_QNTY", "DELIV_PER"]}
    out = {}
    for ln in lines[1:]:
        c = [s.strip() for s in ln.split(",")]
        if len(c) < len(hdr) or c[I["SERIES"]] != "EQ":
            continue
        try:
            dp = float(c[I["DELIV_PER"]])
        except Exception:
            dp = None
        out[c[I["SYMBOL"]]] = {"o": num(c[I["OPEN_PRICE"]]), "h": num(c[I["HIGH_PRICE"]]), "l": num(c[I["LOW_PRICE"]]), "c": num(c[I["CLOSE_PRICE"]]),
                               "v": num(c[I["TTL_TRD_QNTY"]]), "deliv": dp, "pc": num(c[I["PREV_CLOSE"]])}
    return out


def parse_participant(text, day):
    lines = text.splitlines()
    hi = next((i for i in range(min(5, len(lines))) if "Client Type" in lines[i]), -1)
    if hi < 0:
        return None
    hdr = [x.strip() for x in lines[hi].split(",")]
    if "Future Index Long" not in hdr or "Future Index Short" not in hdr:
        return None
    iL, iS = hdr.index("Future Index Long"), hdr.index("Future Index Short")
    for ln in lines[hi + 1:]:
        c = [x.strip() for x in ln.split(",")]
        if c and c[0] == "FII":
            L, S = num(c[iL]), num(c[iS])
            return {"date": day, "long": L, "short": S, "longPct": r4(L / (L + S) * 100)} if L + S > 0 else None
    return None


def breadth_of(dl, day):
    a = d = 0
    for x in dl.values():
        if not x["pc"] or not x["c"]:
            continue
        if x["c"] > x["pc"]: a += 1
        elif x["c"] < x["pc"]: d += 1
    return {"date": day, "adv": a, "dec": d}


# ---------------------------------------------------------------- download
def get(sess, url, tries=2):
    for i in range(tries):
        try:
            r = sess.get(url, headers=HEAD, timeout=40)
            if r.status_code == 200 and r.content:
                return r
            print(f"  {url} -> HTTP {r.status_code}")
            if r.status_code == 404:
                return None
        except Exception as e:
            print(f"  {url} -> {e}")
        time.sleep(3)
    return None


def fo_url(d):
    return f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d.strftime('%Y%m%d')}_F_0000.csv.zip"


def deliv_url(d):
    return f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d.strftime('%d%m%Y')}.csv"


def fii_url(d):
    return f"https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{d.strftime('%d%m%Y')}.csv"


def event_calendar(sess):
    try:
        sess.get("https://www.nseindia.com/", headers={**HEAD, "Accept": "text/html"}, timeout=30)
        r = sess.get("https://www.nseindia.com/api/event-calendar", headers={**HEAD, "Accept": "application/json"}, timeout=30)
        if r.status_code != 200:
            print(f"  event calendar -> HTTP {r.status_code}")
            return None
        out = []
        for e in r.json():
            try:
                d = dt.datetime.strptime(e.get("date", ""), "%d-%b-%Y").date().isoformat()
            except Exception:
                continue
            out.append({"date": d, "symbol": e.get("symbol", ""), "company": e.get("company", ""), "purpose": e.get("purpose", ""), "desc": (e.get("bm_desc") or "")[:200]})
        return out
    except Exception as e:
        print(f"  event calendar -> {e}")
        return None


def next_weekday(d):
    d = d + dt.timedelta(days=1)
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return d


def ban_list(sess, dates):
    """F&O ban list: securities that cannot take fresh F&O positions on that trade date."""
    for d in dates:
        r = None
        for u in (f"https://nsearchives.nseindia.com/archives/fo/sec_ban/fo_secban_{d.strftime('%d%m%Y')}.csv",
                  f"https://nsearchives.nseindia.com/content/fo/fo_secban_{d.strftime('%d%m%Y')}.csv"):
            r = get(sess, u, tries=1)
            if r:
                break
        if not r:
            continue
        syms = []
        for ln in r.content.decode("utf-8", "replace").splitlines()[1:]:
            p = [x.strip().upper() for x in ln.split(",")]
            if len(p) >= 2 and re.match(r"^[A-Z0-9&\-]+$", p[1]):
                syms.append(p[1])
        return {"date": d.isoformat(), "symbols": syms}
    return None


def fii_dii_cash(sess):
    """FII/FPI and DII net buying in the cash market (Rs crore) for the latest day."""
    try:
        sess.get("https://www.nseindia.com/", headers={**HEAD, "Accept": "text/html"}, timeout=30)
        r = sess.get("https://www.nseindia.com/api/fiidiiTradeReact", headers={**HEAD, "Accept": "application/json"}, timeout=30)
        if r.status_code != 200:
            print(f"  FII/DII -> HTTP {r.status_code}")
            return None
        out = []
        for x in r.json():
            try:
                net = float(str(x.get("netValue", "")).replace(",", ""))
            except Exception:
                net = None
            out.append({"cat": str(x.get("category", "")).replace("*", "").strip(), "date": x.get("date", ""), "net": net})
        return out or None
    except Exception as e:
        print(f"  FII/DII -> {e}")
        return None


# ---------------------------------------------------------------- daily history (lets the Sheet backtest OI / options / Greeks rules)
# history.json = {"days": {"YYYY-MM-DD": {"SYM": [oiChg, pxChg, pcr, ceChg, peChg, callWall, putWall, deliv, gexN, dwBias, close]}},
#                 "skip": ["YYYY-MM-DD", ...]}   (skip = weekdays NSE has no file for: holidays)
H_FIELDS = ["oiChg", "pxChg", "pcr", "ceChg", "peChg", "callWall", "putWall", "deliv", "gexN", "dwBias", "close"]


def day_record(fo, dl):
    rec = {}
    opts = {m["sym"]: m for m in (fo or {}).get("options", []) if m.get("type") == "STOCK"}
    for row in (fo or {}).get("rows", []):
        if row.get("type") != "STOCK":
            continue
        s = row["sym"]
        o = opts.get(s, {})
        d = (dl or {}).get(s, {})
        rec[s] = [row.get("oiChg"), row.get("pxChg"), o.get("pcr"), o.get("callChg"), o.get("putChg"), o.get("callWall"), o.get("putWall"),
                  d.get("deliv"), o.get("gexN"), o.get("dwBias"), d.get("c")]
    return rec


def load_history():
    try:
        with open(HIST if os.path.exists(HIST) else HIST_OLD) as f:
            h = json.load(f)
        h.setdefault("days", {}); h.setdefault("skip", [])
        return h
    except Exception:
        return {"fields": H_FIELDS, "days": {}, "skip": []}


def fetch_day(sess, d):
    """F&O + delivery files for one past day -> (fo, delivery); ("holiday", None) when NSE has no file for that day;
    (None, None) when the download failed (tried again on a later run)."""
    try:
        r = sess.get(fo_url(d), headers=HEAD, timeout=40)
    except Exception as e:
        print(f"  history {d}: {e}")
        return None, None
    if r.status_code == 404:
        return "holiday", None
    if r.status_code != 200 or not r.content:
        print(f"  history {d}: HTTP {r.status_code}")
        return None, None
    try:
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            fo = parse_fo(z.read(z.namelist()[0]).decode("utf-8", "replace"), d.isoformat())
    except Exception as e:
        print(f"  history {d}: F&O parse failed ({e})")
        return None, None
    dl = None
    r = get(sess, deliv_url(d), tries=1)
    if r and b"DELIV_PER" in r.content[:400]:
        dl = parse_delivery(r.content.decode("utf-8", "replace"))
    return fo, dl


def update_history(sess, out, today):
    h = load_history()
    before = json.dumps(h, sort_keys=True)
    h["fields"] = H_FIELDS
    if out.get("date") and out.get("fo"):
        h["days"][out["date"]] = day_record(out["fo"], out.get("delivery"))
    latest = dt.date.fromisoformat(out["date"]) if out.get("date") else today
    want = []
    d = latest
    while len(want) < BACKFILL_DAYS:
        d -= dt.timedelta(days=1)
        if d.weekday() < 5:
            want.append(d)
    todo = [x for x in want if x.isoformat() not in h["days"] and x.isoformat() not in h["skip"]][:BACKFILL_PER_RUN]
    for x in todo:
        if time.time() - START > 360:
            print("  history: time limit reached, the next run continues")
            break
        fo, dl = fetch_day(sess, x)
        if fo == "holiday":
            h["skip"].append(x.isoformat())
            print(f"  history: no NSE file for {x} (holiday)")
        elif fo:
            h["days"][x.isoformat()] = day_record(fo, dl)
            print(f"  history: added {x} ({len(h['days'][x.isoformat()])} stocks)")
    keep = sorted(h["days"].keys())[-HIST_DAYS:]
    h["days"] = {k: h["days"][k] for k in keep}
    h["skip"] = sorted(set(h["skip"]))[-120:]
    if json.dumps(h, sort_keys=True) == before:
        print(f"History unchanged: {len(h['days'])} days")
        return False
    os.makedirs(os.path.dirname(HIST), exist_ok=True)
    with open(HIST, "w") as f:
        json.dump(h, f, separators=(",", ":"))
    print(f"Wrote {HIST}: {len(h['days'])} days ({min(h['days']) if h['days'] else '-'} to {max(h['days']) if h['days'] else '-'})")
    return True


# which part of the file each error message is about
ERROR_KEY = {"F&O": "fo", "delivery": "delivery", "participant": "fii", "F&O ban": "ban", "FII/DII": "fiidii", "NSE event": "events"}


def merge_with_previous(out):
    """The job runs several times a day. For the same trading day, keep any part an earlier run got and this one
    could not (NSE sometimes answers only part of the requests), and report whether anything really changed,
    so an unchanged file is not committed again."""
    try:
        with open(OUT) as f:
            old = json.load(f)
    except Exception:
        return out, True
    if old.get("date") and old.get("date") == out.get("date"):
        for k in ("fo", "delivery", "breadth", "fii", "fiidii", "events", "ban"):
            if not out.get(k) and old.get(k):
                out[k] = old[k]
        keep = []
        for e in out["errors"]:
            key = next((v for p, v in sorted(ERROR_KEY.items(), key=lambda x: -len(x[0])) if e.startswith(p)), None)
            if key is None or not out.get(key):
                keep.append(e)
        out["errors"] = keep
    same = {k: v for k, v in out.items() if k != "generated_at"} == {k: v for k, v in old.items() if k != "generated_at"}
    return out, not same


# ---------------------------------------------------------------- when a run that got nothing is a real failure
# NSE sometimes does not answer GitHub's servers for a few minutes. A run that gets nothing keeps the previous file.
# That only matters when the file is missing a trading day that is due by now, so only then does the run fail
# (red in GitHub, with an email). Otherwise it ends OK with a warning, because nothing is missing.
DUE_BY_HM = (21, 0)   # from 9 PM IST the day's NSE files are expected in the file (they normally come out ~7-8 PM)


def nse_holidays():
    """Weekdays NSE is shut: days this script's history found no NSE file for, plus the NSE holiday list that the
    other screener saves in data/latest.json (only read here, never changed)."""
    out = set(load_history().get("skip") or [])
    try:
        with open(os.path.join(os.path.dirname(OUT), "latest.json")) as f:
            out.update(x for x in (json.load(f).get("holidays") or []) if isinstance(x, str))
    except Exception:
        pass
    return out


def due_day(now, holidays):
    """The latest trading day whose NSE files should already be in the file at `now` (IST)."""
    d = now.date()
    if (now.hour, now.minute) < DUE_BY_HM:
        d -= dt.timedelta(days=1)
    while d.weekday() >= 5 or d.isoformat() in holidays:
        d -= dt.timedelta(days=1)
    return d


def find_fo(sess, today):
    """Newest F&O bhavcopy of the last few weekdays -> (fo, day, errors)."""
    errors = []
    for back in range(0, 6):
        d = today - dt.timedelta(days=back)
        if d.weekday() >= 5:
            continue
        print(f"Trying F&O bhavcopy for {d}")
        r = get(sess, fo_url(d))
        if r:
            fo = None
            try:
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    fo = parse_fo(z.read(z.namelist()[0]).decode("utf-8", "replace"), d.isoformat())
            except Exception as e:
                errors.append(f"F&O parse failed for {d}: {e}")
            if fo:
                return fo, d, errors
    return None, None, errors


def keep_previous_exit_code(now):
    """Exit code for a run that got no F&O file and kept the previous one: 0 if that file already has the day due."""
    want = due_day(now, nse_holidays())
    try:
        with open(OUT) as f:
            have = json.load(f).get("date")
    except Exception:
        have = None
    if have and have >= want.isoformat():
        print(f"::warning::NSE did not answer this run, but stockedge_latest.json already has {have}, "
              f"the latest trading day due by now - nothing is missing")
        return 0
    print(f"::error::NSE did not answer and stockedge_latest.json has {have or 'no day'} while {want} is due - "
          f"the Sheet stays a day behind until a later run gets it")
    return 1


def main():
    sess = requests.Session()
    today = dt.datetime.now(IST).date()
    fo, day, errors = find_fo(sess, today)
    if not fo and time.time() - START < 150:
        print("NSE gave no F&O file - waiting 45 s and trying once more")
        time.sleep(45)
        sess = requests.Session()
        fo, day, errors = find_fo(sess, today)
    if not fo:
        errors.append("F&O bhavcopy not reachable from GitHub")
    out = {"generated_at": dt.datetime.now(IST).isoformat(timespec="seconds"), "date": day.isoformat() if day else None,
           "fo": fo, "delivery": None, "breadth": None, "fii": None, "events": None, "ban": None, "fiidii": None, "errors": errors}
    if day:
        r = get(sess, deliv_url(day))
        if r and b"DELIV_PER" in r.content[:400]:
            dl = parse_delivery(r.content.decode("utf-8", "replace"))
            out["delivery"] = dl
            out["breadth"] = breadth_of(dl, day.isoformat())
        else:
            errors.append("delivery file not available")
        r = get(sess, fii_url(day))
        out["fii"] = parse_participant(r.content.decode("utf-8", "replace"), day.isoformat()) if r else None
        if not out["fii"]:
            errors.append("participant OI not available")
    out["ban"] = ban_list(sess, [next_weekday(today), today])
    if out["ban"] is None:
        errors.append("F&O ban list not available")
    out["fiidii"] = fii_dii_cash(sess)
    if out["fiidii"] is None:
        errors.append("FII/DII cash data not available")
    out["events"] = event_calendar(sess)
    if out["events"] is None:
        errors.append("NSE event calendar not reachable")
    # keep the previous file if this run got nothing at all (so a bad run never wipes good data)
    if not fo and os.path.exists(OUT):
        print("No new data – keeping previous latest.json")
        print("Errors:", errors)
        return keep_previous_exit_code(dt.datetime.now(IST))
    out, changed = merge_with_previous(out)
    try:
        update_history(sess, out, today)
    except Exception as e:
        print(f"History update failed: {e}")
    if not changed:
        print(f"No change – latest.json already has everything for {out['date']} (ban list {(out['ban'] or {}).get('date')})")
        return 0
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"Wrote {OUT}: date {out['date']}, {len(fo['rows']) if fo else 0} futures, {len(fo['options']) if fo else 0} option chains, "
          f"{len(out['delivery'] or {})} delivery rows, FII {'ok' if out['fii'] else 'n/a'}, events {len(out['events'] or [])}, "
          f"ban {len(out['ban']['symbols']) if out['ban'] else 'n/a'}, FII/DII cash {'ok' if out['fiidii'] else 'n/a'}")
    print("Errors:", errors)
    return 0 if fo else 1


if __name__ == "__main__":
    sys.exit(main())
