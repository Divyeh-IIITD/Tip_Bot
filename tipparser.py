"""Turn a raw Telegram message into a structured tip, or None if it is not one."""
import json
import logging
import re

import requests

log = logging.getLogger("tipscore.parser")

SYSTEM = """You extract trading tips from Telegram messages posted by Indian stock channels.
Reply with ONLY a JSON object with these keys:
"is_tip": true or false (false for news, chatter, ads, or results of old calls),
"instrument": "equity" or "option" or "future" or "other",
"ticker": NSE symbol in capitals without exchange prefix, or null,
"side": "BUY" or "SELL" or null,
"entry": number or null (the price after words like above, at, CMP, buy at, @),
"target": number or null (first target only),
"stop": number or null.
Never invent numbers that are not in the message."""

_NUM = r"(\d+(?:\.\d+)?)"
_POSITIONAL_BUY = re.compile(
    r"(?im)^\s*([A-Z][A-Z0-9&\-]{1,15})\s*\r?\n\s*looks\s+good\s+above\s+" + _NUM
)
_POINT_TARGET = re.compile(
    r"(?i)\btargets?\s+" + _NUM + r"(?:\s*[-,]\s*\d+(?:\.\d+)?)*\s+points?\s+from\s+entry\b"
)


def _num(x):
    try:
        v = float(x)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def _numbers_in(text):
    out = set()
    for m in re.findall(r"\d[\d,]*\.?\d*", text):
        try:
            out.add(float(m.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return out


def _clean(d, text):
    if not isinstance(d, dict) or not d.get("is_tip"):
        return None
    t = d.get("ticker")
    if not isinstance(t, str):
        return None
    t = re.sub(r"^(NSE|BSE)[:\s]+", "", t.strip().upper()).replace(" ", "")
    side = d.get("side")
    side = side.upper() if isinstance(side, str) else None
    if not t or side not in ("BUY", "SELL"):
        return None
    inst = d.get("instrument")
    if inst not in ("equity", "option", "future", "other"):
        inst = "other"
    if re.search(r"\b\d{3,6}\s*(CE|PE)\b", text, re.I):
        inst = "option"
    present = _numbers_in(text)
    vals = {}
    for k in ("entry", "target", "stop"):
        v = _num(d.get(k))
        # anti-hallucination: a number the model returns must really appear in the message
        vals[k] = v if v is not None and v in present else None
    return {"ticker": t, "side": side, "instrument": inst, **vals}


def llm_parse(text, cfg):
    llm = cfg.get("llm", {})
    try:
        r = requests.post(
            llm.get("url", "http://localhost:11434/api/chat"),
            json={
                "model": llm.get("model", "llama3.1:8b"),
                "stream": False,
                "format": "json",
                "options": {"temperature": 0, "num_ctx": llm.get("num_ctx", 4096)},
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": text[:2000]},
                ],
            },
            timeout=120,
        )
        r.raise_for_status()
        return _clean(json.loads(r.json()["message"]["content"]), text)
    except Exception as e:  # Ollama not running, bad JSON, etc.
        log.warning("LLM parse failed (%s), using regex fallback", e)
        return None


def regex_parse(text):
    side_m = re.search(r"\b(?i:buy|long|sell|short)\b", text)
    positional_m = _POSITIONAL_BUY.search(text)
    if not side_m and not positional_m:
        return None
    if side_m:
        side = "BUY" if side_m.group(0).lower() in ("buy", "long") else "SELL"
        m = re.search(r"(?i:buy|long|sell|short)\s+([A-Z][A-Z0-9&\-]{1,15})\b", text)
        if not m:
            return None
        ticker = m.group(1)
    else:
        side = "BUY"
        ticker = positional_m.group(1).upper()

    def grab(pattern):
        g = re.search(pattern, text)
        return _num(g.group(1)) if g else None

    inst = "option" if re.search(r"\b\d{3,6}\s*(CE|PE)\b", text, re.I) else "equity"
    entry = grab(r"(?i:(?:above|at|cmp|entry|@)\s*:?\s*)" + _NUM)
    target = grab(r"(?i:(?:target|tgt|tp)s?\s*:?\s*)" + _NUM)
    point_target = _POINT_TARGET.search(text)
    if point_target and entry is not None:
        target = entry + float(point_target.group(1))
    return {
        "ticker": ticker,
        "side": side,
        "instrument": inst,
        "entry": entry,
        "target": target,
        "stop": grab(r"(?i:(?:sl|stop\s*loss|stoploss)\s*:?\s*)" + _NUM),
    }


def parse_tip(text, cfg):
    text = (text or "").strip()
    if len(text) < 8:
        return None
    rx = regex_parse(text)
    if rx and _POSITIONAL_BUY.search(text) and _POINT_TARGET.search(text):
        return rx
    tip = llm_parse(text, cfg)
    if tip is None:
        return rx
    if rx and rx["ticker"] == tip["ticker"]:  # fill in numbers the LLM missed
        for k in ("entry", "target", "stop"):
            if tip[k] is None and rx[k] is not None:
                tip[k] = rx[k]
    return tip