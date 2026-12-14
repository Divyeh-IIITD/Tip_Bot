"""SQLite log of every scored tip, so outcomes can be checked later."""
import json
import sqlite3
import time

DB = "tips.db"


def _conn():
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS tips(
        id INTEGER PRIMARY KEY, ts REAL, channel TEXT, raw TEXT, ticker TEXT, ysym TEXT,
        side TEXT, entry REAL, target REAL, stop REAL, price_at_tip REAL, score REAL,
        breakdown TEXT, outcome TEXT, ret_pct REAL)""")
    return c


def log_tip(channel, raw, tip, ysym, res):
    with _conn() as c:
        c.execute(
            "INSERT INTO tips(ts,channel,raw,ticker,ysym,side,entry,target,stop,price_at_tip,score,breakdown)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), channel, raw, tip["ticker"], ysym, tip["side"], tip["entry"], tip["target"],
             tip["stop"], res["price"], res["overall"],
             json.dumps({k: v[0] for k, v in res["parts"].items()})),
        )


def pending():
    with _conn() as c:
        return c.execute(
            "SELECT id,ts,ysym,target,stop,price_at_tip,score FROM tips WHERE outcome IS NULL OR outcome='open'"
        ).fetchall()


def set_outcome(tip_id, outcome, ret_pct):
    with _conn() as c:
        c.execute("UPDATE tips SET outcome=?, ret_pct=? WHERE id=?", (outcome, ret_pct, tip_id))


def finished():
    with _conn() as c:
        return c.execute("SELECT score,outcome,ret_pct FROM tips WHERE outcome IS NOT NULL").fetchall()
