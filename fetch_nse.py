"""
NSE bridge for the Stock Screener Agent.

Runs on GitHub Actions every weekday evening. Downloads NSE's public end-of-day files
(F&O bhavcopy, delivery bhavcopy, participant-wise open interest) and the NSE event
calendar, computes the same summaries the Google Sheet script uses, and writes
data/latest.json. The Google Sheet reads that file (Google's servers cannot reach NSE).

Logic mirrors the Apps Script functions parseFO_, optionMetrics_, classifyBuildup_,
parseDelivery_, parseParticipant_ and breadthOf_ (tests check they give identical results).

v2 (Dec 2026) also adds, each optional and never able to break the main file:
  holidays  - NSE's official trading-holiday list (equity segment)
  flows     - FII/FPI and DII net buying in the cash market (provisional, Rs crore)
  deals     - today's bulk and block deals
v3 (Dec 2026):
  options Greeks per underlying (Black-Scholes with each strike's own implied volatility):
    dflow  - delta-weighted fresh put writing vs call writing (-1..1, >0 = put writers stronger = supportive)
    gWall  - strike above the price with the largest call gamma x open interest (where call writers defend)
    gRoom  - % from the price up to that gamma wall
    gex    - dealer gamma balance (-1..1, >0 = dealers long gamma = moves get damped; used for NIFTY)
  --premarket mode: GIFT Nifty before the Indian open -> data/premarket.json
"""
import csv
import datetime as dt
import io
import json
import math
import os
import sys
import time
import zipfile

import requests

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
HEAD = {"User-Agent": UA, "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9", "Referer": "https://www.nseindia.com/"}
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "latest.json")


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


RATE = 0.065   # risk-free rate used for the Greeks (approx. Indian T-bill yield)


def _ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _npdf(x):
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def bs_price(S, K, T, vol, call):
    if vol <= 0 or T <= 0 or S <= 0 or K <= 0:
        return max(0.0, (S - K) if call else (K - S))
    d1 = (math.log(S / K) + (RATE + vol * vol / 2) * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    if call:
        return S * _ncdf(d1) - K * math.exp(-RATE * T) * _ncdf(d2)
    return K * math.exp(-RATE * T) * _ncdf(-d2) - S * _ncdf(-d1)


def implied_vol(price, S, K, T, call):
    """Bisection on Black-Scholes; None when the price is below intrinsic value or unusable."""
    if not price or price <= 0 or T <= 0:
        return None
    intrinsic = max(0.0, (S - K * math.exp(-RATE * T)) if call else (K * math.exp(-RATE * T) - S))
    if price < intrinsic + 1e-6:
        return None
    lo, hi = 0.01, 3.0
    if bs_price(S, K, T, hi, call) < price:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if bs_price(S, K, T, mid, call) > price:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def greeks(S, K, T, vol):
    """Call delta, put delta, gamma (same for calls and puts)."""
    if vol is None or vol <= 0 or T <= 0:
        return None
    d1 = (math.log(S / K) + (RATE + vol * vol / 2) * T) / (vol * math.sqrt(T))
    g = _npdf(d1) / (S * vol * math.sqrt(T))
    return _ncdf(d1), _ncdf(d1) - 1, g


def chain_greeks(chain, spot, days, atm_iv):
    """Delta-weighted fresh writing, call-gamma wall and dealer gamma for one expiry."""
    T = max(days, 0.5) / 365
    P = C = 0.0
    gex_num = gex_den = 0.0
    wall, wall_v = None, 0.0
    for r in chain:
        K = r["k"]
        vc = implied_vol(r["ce"], spot, K, T, True) or atm_iv
        vp = implied_vol(r["pe"], spot, K, T, False) or atm_iv
        gc, gp = greeks(spot, K, T, vc), greeks(spot, K, T, vp)
        if gc:
            C += max(r["ceD"], 0) * gc[0]
            gex_num += r["ceOi"] * gc[2]; gex_den += r["ceOi"] * gc[2]
            if K > spot and r["ceOi"] * gc[2] > wall_v:
                wall, wall_v = K, r["ceOi"] * gc[2]
        if gp:
            P += max(r["peD"], 0) * abs(gp[1])
            gex_num -= r["peOi"] * gp[2]; gex_den += r["peOi"] * gp[2]
    return {
        "dflow": r4((P - C) / (P + C)) if (P + C) > 0 else None,
        "gWall": wall,
        "gRoom": r4((wall / spot - 1) * 100) if wall else None,
        "gex": r4(gex_num / gex_den) if gex_den > 0 else None,
    }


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
    try:
        gk = chain_greeks(chain, spot, days, iv / 100 if iv else None)
    except Exception:
        gk = {"dflow": None, "gWall": None, "gRoom": None, "gex": None}
    return {
        **gk,
        "sym": sym, "type": o["type"], "spot": spot, "xp": xp, "days": days, "pcr": r4(pcr),
        "pcrChg": r4(pcr - pcr_prev) if pcr_prev is not None else None, "maxPain": max_pain,
        "putWall": pw["k"] if pw else None, "callWall": cw["k"] if cw else None, "roomPct": r4(room), "supportPct": r4(support),
        "freshPut": fp["k"] if fp else None, "freshCall": fc["k"] if fc else None, "putChg": pe_d, "callChg": ce_d,
        "straddle": r4(straddle), "expMove": r4(exp_move), "iv": r4(iv),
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


_WARM = {"done": False}


def api(sess, path):
    """JSON from nseindia.com/api (needs the cookies the home page sets). None on any problem."""
    try:
        if not _WARM["done"]:
            sess.get("https://www.nseindia.com/", headers={**HEAD, "Accept": "text/html"}, timeout=30)
            _WARM["done"] = True
        r = sess.get("https://www.nseindia.com" + path, headers={**HEAD, "Accept": "application/json"}, timeout=30)
        if r.status_code != 200:
            print(f"  {path} -> HTTP {r.status_code}")
            return None
        return r.json()
    except Exception as e:
        print(f"  {path} -> {e}")
        return None


def num2(x):
    """Numbers as NSE writes them: '1,234.56', '-', ''."""
    try:
        v = float(str(x).replace(",", "").strip())
        return v if math.isfinite(v) else None
    except Exception:
        return None


def ddmmmyyyy(s):
    for fmt in ("%d-%b-%Y", "%d-%B-%Y", "%d %b %Y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(str(s).strip(), fmt).date().isoformat()
        except Exception:
            pass
    return None


def parse_holidays(j):
    """holiday-master: {"CM": [{"tradingDate": "26-Jan-2027", ...}], "FO": [...]} -> sorted ISO dates (equity segment)."""
    if not isinstance(j, dict):
        return None
    rows = j.get("CM") or j.get("FO") or []
    out = sorted({d for d in (ddmmmyyyy(r.get("tradingDate")) for r in rows if isinstance(r, dict)) if d})
    return out or None


def parse_flows(j):
    """fiidiiTradeReact: [{"category": "DII **", "date": "09-Dec-2026", "buyValue": .., "sellValue": .., "netValue": ..}, ...]"""
    if not isinstance(j, list):
        return None
    out = {"date": None, "fii": None, "dii": None}
    for r in j:
        if not isinstance(r, dict):
            continue
        cat = str(r.get("category", "")).upper()
        net = num2(r.get("netValue"))
        if net is None:
            b, s_ = num2(r.get("buyValue")), num2(r.get("sellValue"))
            net = None if b is None or s_ is None else b - s_
        d = ddmmmyyyy(r.get("date"))
        if d:
            out["date"] = max(out["date"] or d, d)
        if "FII" in cat or "FPI" in cat:
            out["fii"] = net
        elif "DII" in cat:
            out["dii"] = net
    return out if out["fii"] is not None and out["date"] else None


def parse_deals(text, kind):
    """bulk.csv / block.csv from nsearchives: Date, Symbol, Security Name, Client Name, Buy / Sell, Quantity Traded, Trade Price / Wght. Avg. Price, Remarks"""
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return []
    hdr = [h.strip().lower() for h in rows[0]]

    def col(*keys):
        for i, h in enumerate(hdr):
            if all(k in h for k in keys):
                return i
        return -1
    iD, iS, iC, iB, iQ, iP = col("date"), col("symbol"), col("client"), col("buy"), col("quantity"), col("price")
    if iS < 0 or iQ < 0:
        return []
    out = []
    for r in rows[1:]:
        if len(r) <= max(iS, iQ):
            continue
        sym = r[iS].strip()
        if not sym:
            continue
        out.append({"date": ddmmmyyyy(r[iD]) if iD >= 0 else None, "sym": sym, "kind": kind, "client": r[iC].strip()[:80] if iC >= 0 else "",
                    "side": r[iB].strip().title() if iB >= 0 else "", "qty": num2(r[iQ]), "price": num2(r[iP]) if iP >= 0 else None})
    return out


def event_calendar(sess):
    try:
        data = api(sess, "/api/event-calendar")
        if data is None:
            return None
        out = []
        for e in data:
            try:
                d = dt.datetime.strptime(e.get("date", ""), "%d-%b-%Y").date().isoformat()
            except Exception:
                continue
            out.append({"date": d, "symbol": e.get("symbol", ""), "company": e.get("company", ""), "purpose": e.get("purpose", ""), "desc": (e.get("bm_desc") or "")[:200]})
        return out
    except Exception as e:
        print(f"  event calendar -> {e}")
        return None


def premarket():
    """GIFT Nifty before the Indian open (NSE marketStatus). Writes data/premarket.json; keeps nothing on failure."""
    sess = requests.Session()
    out = {"generated_at": dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "gift": None, "errors": []}
    j = api(sess, "/api/marketStatus")
    g = None
    if isinstance(j, dict):
        for k, v in j.items():
            if "gift" in str(k).lower() and isinstance(v, dict):
                g = v
                break
    if g:
        def pick(*names):
            for n in names:
                for k, v in g.items():
                    if str(k).lower() == n.lower():
                        return v
            return None
        last, chg, pct = num2(pick("LASTPRICE", "lastPrice")), num2(pick("DAYCHANGE", "change")), num2(pick("PERCHANGE", "pChange"))
        out["gift"] = {"last": last, "chg": chg, "pct": pct, "time": str(pick("TIMESTMP", "timestamp") or ""), "expiry": str(pick("EXPIRYDATE", "expiryDate") or "")}
    else:
        out["errors"].append("GIFT Nifty not found in NSE marketStatus")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(os.path.join(os.path.dirname(OUT), "premarket.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("premarket:", out)
    return 0


def main():
    sess = requests.Session()
    today = dt.datetime.now(IST).date()
    errors, fo, day = [], None, None
    for back in range(0, 6):
        d = today - dt.timedelta(days=back)
        if d.weekday() >= 5:
            continue
        print(f"Trying F&O bhavcopy for {d}")
        r = get(sess, fo_url(d))
        if r:
            try:
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    fo = parse_fo(z.read(z.namelist()[0]).decode("utf-8", "replace"), d.isoformat())
            except Exception as e:
                errors.append(f"F&O parse failed for {d}: {e}")
            if fo:
                day = d
                break
    if not fo:
        errors.append("F&O bhavcopy not reachable from GitHub")
    out = {"generated_at": dt.datetime.now(IST).isoformat(timespec="seconds"), "date": day.isoformat() if day else None,
           "fo": fo, "delivery": None, "breadth": None, "fii": None, "events": None, "errors": errors}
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
    out["events"] = event_calendar(sess)
    if out["events"] is None:
        errors.append("NSE event calendar not reachable")
    # v2 extras – each is optional
    try:
        out["holidays"] = parse_holidays(api(sess, "/api/holiday-master?type=trading"))
    except Exception as e:
        out["holidays"] = None
        print("  holidays ->", e)
    if not out["holidays"]:
        errors.append("NSE holiday list not reachable")
    try:
        out["flows"] = parse_flows(api(sess, "/api/fiidiiTradeReact"))
    except Exception as e:
        out["flows"] = None
        print("  flows ->", e)
    if not out["flows"]:
        errors.append("FII/DII cash flows not reachable")
    deals = []
    for kind, url in (("Bulk", "https://nsearchives.nseindia.com/content/equities/bulk.csv"), ("Block", "https://nsearchives.nseindia.com/content/equities/block.csv")):
        try:
            r = get(sess, url, tries=1)
            if r:
                deals += parse_deals(r.content.decode("utf-8", "replace"), kind)
        except Exception as e:
            print(f"  {kind} deals ->", e)
    ddate = max([d["date"] for d in deals if d.get("date")] or [None]) if deals else None
    out["deals"] = {"date": ddate or (day.isoformat() if day else None), "rows": deals[:400]} if deals else None
    # keep the previous file if this run got nothing at all (so a bad run never wipes good data)
    if not fo and os.path.exists(OUT):
        print("No new data – keeping previous latest.json")
        print("Errors:", errors)
        return 1
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"Wrote {OUT}: date {out['date']}, {len(fo['rows']) if fo else 0} futures, {len(fo['options']) if fo else 0} option chains, "
          f"{len(out['delivery'] or {})} delivery rows, FII {'ok' if out['fii'] else 'n/a'}, events {len(out['events'] or [])}, "
          f"holidays {len(out['holidays'] or [])}, flows {'ok' if out['flows'] else 'n/a'}, deals {len((out['deals'] or {}).get('rows', []))}")
    print("Errors:", errors)
    return 0 if fo else 1


if __name__ == "__main__":
    sys.exit(premarket() if "--premarket" in sys.argv else main())
