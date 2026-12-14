"""Check how logged tips played out and whether high scores actually did better.  Run: python review.py"""
import time
from datetime import datetime

import yfinance as yf

import store
from main import load_config


def main():
    rv = load_config().get("review", {})
    min_age, expire = rv.get("min_age_days", 5), rv.get("expire_days", 30)
    now = time.time()
    for tid, ts, ysym, target, stop, p0, _score in store.pending():
        age = (now - ts) / 86400
        if age < min_age:
            continue
        h = yf.Ticker(ysym).history(start=datetime.fromtimestamp(ts).date().isoformat())
        if h.empty:
            continue
        hit_t = target is not None and float(h["High"].max()) >= target
        hit_s = stop is not None and float(h["Low"].min()) <= stop
        ret = (float(h["Close"].iloc[-1]) / p0 - 1) * 100
        if hit_t and hit_s:
            outcome = "ambiguous"  # daily data cannot tell which came first
        elif hit_t:
            outcome = "target"
        elif hit_s:
            outcome = "stop"
        else:
            outcome = "expired" if age > expire else "open"
        store.set_outcome(tid, outcome, ret)

    rows = [r for r in store.finished() if r[1] in ("target", "stop", "expired", "ambiguous")]
    print(f"{len(rows)} finished tips")
    for name, sel in (("score >= 7", lambda s: s >= 7), ("score 5-7", lambda s: 5 <= s < 7), ("score < 5", lambda s: s < 5)):
        g = [r for r in rows if sel(r[0])]
        if g:
            wins = sum(1 for r in g if r[1] == "target")
            avg = sum(r[2] for r in g) / len(g)
            print(f"{name}: {len(g)} tips, {wins} hit target, avg return {avg:+.1f}%")
    print("Do not trust the score until high-score tips clearly beat low-score ones over many tips.")


if __name__ == "__main__":
    main()
