"""Fetch price history, fundamentals, headlines and earnings date from Yahoo Finance (NSE first, then BSE)."""
import logging
from datetime import date, datetime

import yfinance as yf

log = logging.getLogger("tipscore.market")

# Tipster shorthand -> exchange symbol. Extend in config.toml under [aliases]. Verify before relying on these.
DEFAULT_ALIASES = {
    "MOTILALOSWAL": "MOTILALOFS",
    "MOSL": "MOTILALOFS",
    "PETRONETLNG": "PETRONET",
    "BAJAJAUTO": "BAJAJ-AUTO",
    "L&T": "LT",
    "ZOMATO": "ETERNAL",
}


def suggest_symbols(name, limit=4):
    """Yahoo search suggestions for an unknown name. Shown to the user, never used automatically."""
    try:
        quotes = yf.Search(name, max_results=8).quotes
    except Exception as e:
        log.debug("search failed: %s", e)
        return []
    out = []
    for q in quotes:
        sym = q.get("symbol", "")
        if sym.endswith((".NS", ".BO")):
            out.append(f"{sym} ({q.get('shortname') or q.get('longname') or '?'})")
    return out[:limit]


def _safe(fn, default):
    try:
        v = fn()
        return v if v is not None else default
    except Exception as e:
        log.debug("market lookup failed: %s", e)
        return default


def _headlines(news):
    out = []
    for item in news or []:
        title = item.get("title") or (item.get("content") or {}).get("title")
        if title:
            out.append(title)
    return out


def fetch_market(symbol):
    t = None
    ysym = None
    hist = None
    for suffix in (".NS", ".BO"):
        cand = yf.Ticker(symbol + suffix)
        h = _safe(lambda: cand.history(period="1y", interval="1d", auto_adjust=True), None)
        if h is not None and not h.empty:
            h = h.dropna(subset=["Close"])  # Yahoo can return a blank row for today
            h["Volume"] = h["Volume"].fillna(0)
        if h is not None and len(h) >= 60:
            t, ysym, hist = cand, symbol + suffix, h
            break
    if hist is None:
        return None

    info = _safe(lambda: t.info, {})
    cal = _safe(lambda: t.calendar, {})
    earn_days = None
    if isinstance(cal, dict):
        ed = cal.get("Earnings Date")
        first = ed[0] if isinstance(ed, (list, tuple)) and ed else ed
        if isinstance(first, datetime):
            first = first.date()
        if isinstance(first, date):
            earn_days = (first - date.today()).days
    return {
        "symbol": ysym,
        "hist": hist,
        "info": info if isinstance(info, dict) else {},
        "earnings_days": earn_days,
        "headlines": _headlines(_safe(lambda: t.news, [])),
    }