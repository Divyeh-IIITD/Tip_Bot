"""Rules-based 1-10 score. Each component is scored 0-10 on its own, with plain-English reasons."""
import re
from datetime import datetime

import numpy as np

from candles import MARKET_TIMEZONE, completed_daily_history, score_candles

WEIGHTS = {
    "trend": 0.15,
    "rsi": 0.10,
    "candles": 0.10,
    "valuation": 0.10,
    "liquidity": 0.15,
    "trade": 0.20,
    "event": 0.10,
    "sentiment": 0.10,
}
assert sum(WEIGHTS.values()) == 1.0

RSI_PERIOD = 14
RSI_CHANGE_DAYS = 5
RSI_OVERSOLD_MAX = 30
RSI_LOW_RANGE_MAX = 40
RSI_MOMENTUM_MIN = 55
RSI_MOMENTUM_MAX = 68
RSI_STRETCHED_MAX = 75
RED_FLAGS = [
    r"guarantee", r"100\s*%\s*(sure|safe|profit)", r"sure\s*shot", r"jackpot", r"risk[\s-]*free",
    r"\boperator", r"multibagger", r"don'?t miss", r"last chance", r"double (your|money)",
    r"no loss", r"\binsider",
]


def _clamp(x, lo=0.0, hi=10.0):
    return max(lo, min(hi, x))


def rsi(close, n=14):
    values = _rsi_values(close, n)
    return float(values[-1]) if len(values) and np.isfinite(values[-1]) else 50.0


def _rsi_values(close, n=14):
    """Return Wilder-smoothed RSI values, seeded from the first n price changes."""
    values = np.asarray(close, dtype=float)
    result = np.full(len(values), np.nan)
    if n < 1 or len(values) <= n:
        return result

    changes = np.diff(values)
    gains = np.maximum(changes, 0)
    losses = np.maximum(-changes, 0)
    average_gain = float(np.mean(gains[:n]))
    average_loss = float(np.mean(losses[:n]))

    def value(gain, loss):
        if loss == 0:
            return 100.0 if gain > 0 else 50.0
        return 100 - 100 / (1 + gain / loss)

    result[n] = value(average_gain, average_loss)
    for i in range(n + 1, len(values)):
        average_gain = ((n - 1) * average_gain + gains[i - 1]) / n
        average_loss = ((n - 1) * average_loss + losses[i - 1]) / n
        result[i] = value(average_gain, average_loss)
    return result


def _now_ist():
    return datetime.now(MARKET_TIMEZONE)


def score_trend(hist):
    close = hist["Close"]
    c = float(close.iloc[-1])
    s, why = 5.0, []
    s50 = float(close.rolling(50).mean().iloc[-1])
    s += 1.5 if c > s50 else -1.5
    why.append(f"price {'above' if c > s50 else 'below'} 50-day average")
    if len(close) >= 200:
        s200 = float(close.rolling(200).mean().iloc[-1])
        s += 1.5 if c > s200 else -1.5
        why.append(f"price {'above' if c > s200 else 'below'} 200-day average")
    return _clamp(s), why


def score_rsi(hist):
    """Score the latest completed daily RSI(14) and its five-session direction."""
    if hist is None or "Close" not in hist:
        return 5.0, ["RSI unavailable (neutral): closing-price data missing"]

    completed, why = completed_daily_history(hist, _now_ist())
    close = completed["Close"].dropna().to_numpy(dtype=float)
    min_closes = RSI_PERIOD + RSI_CHANGE_DAYS + 1
    if len(close) < min_closes:
        return 5.0, [f"RSI unavailable (neutral): need {min_closes} completed daily closes"] + why

    values = _rsi_values(close, RSI_PERIOD)
    latest, earlier = values[-1], values[-1 - RSI_CHANGE_DAYS]
    if not np.isfinite(latest) or not np.isfinite(earlier):
        return 5.0, ["RSI unavailable (neutral): insufficient valid daily prices"] + why

    if latest < RSI_OVERSOLD_MAX:
        score, description = 4.0, "oversold, falling-knife risk"
    elif latest < RSI_LOW_RANGE_MAX:
        score, description = 6.0, "near the low end of the range"
    elif latest < RSI_MOMENTUM_MIN:
        score, description = 6.0, "neutral range"
    elif latest < RSI_MOMENTUM_MAX:
        score, description = 8.0, "healthy momentum"
    elif latest <= RSI_STRETCHED_MAX:
        score, description = 5.0, "stretched"
    else:
        score, description = 2.0, "overbought, chasing risk"

    change = latest - earlier
    if change > 0:
        direction, adjustment = "rising", 1
        why.append(f"RSI rose {change:.1f} points over {RSI_CHANGE_DAYS} days (+1 score point)")
    elif change < 0:
        direction, adjustment = "falling", -1
        why.append(f"RSI fell {abs(change):.1f} points over {RSI_CHANGE_DAYS} days (-1 score point)")
    else:
        direction, adjustment = "unchanged", 0
        why.append(f"RSI unchanged over {RSI_CHANGE_DAYS} days (no score adjustment)")
    why.insert(0, f"RSI {latest:.1f}, {direction}: {description}")
    return _clamp(score + adjustment, 0, 10), why


def score_liquidity(hist):
    recent = hist.tail(20)
    turnover = float((recent["Close"] * recent["Volume"]).mean())  # rupees per day
    cr = turnover / 1e7
    if cr >= 50:
        s = 10
    elif cr >= 10:
        s = 8
    elif cr >= 2:
        s = 5
    elif cr >= 0.5:
        s = 3
    else:
        s = 1
    return float(s), [f"avg daily turnover about Rs {cr:.1f} crore"]


def score_valuation(info):
    keys = ("trailingPE", "debtToEquity", "earningsGrowth", "profitMargins")
    if not any(info.get(k) is not None for k in keys):
        return 5.0, ["fundamentals unavailable (neutral)"]
    s, why = 5.0, []
    pe, de, g, m = (info.get(k) for k in keys)
    if pe is None or pe <= 0:
        s -= 1
        why.append("no positive P/E (loss-making or no data)")
    elif pe > 60:
        s -= 1.5
        why.append(f"P/E {pe:.0f} is rich")
    elif pe < 25:
        s += 1
        why.append(f"P/E {pe:.0f} is moderate")
    if de is not None:
        if de > 150:
            s -= 1.5
            why.append("high debt/equity")
        elif de < 50:
            s += 0.5
            why.append("low debt")
    if g is not None:
        s += 1.5 if g > 0.10 else (-1.5 if g < 0 else 0)
        why.append(f"earnings growth {g * 100:.0f}%")
    if m is not None and m > 0.10:
        s += 1
        why.append(f"profit margin {m * 100:.0f}%")
    return _clamp(s), why


def score_trade(tip, price):
    entry, target, stop = tip.get("entry"), tip.get("target"), tip.get("stop")
    why = []
    if stop is None:
        return 3.0, ["no stop-loss given"]
    if entry and abs(price - entry) / entry > 0.15:
        return 0.0, [f"entry {entry:g} is {abs(price - entry) / entry * 100:.0f}% away from the live price "
                     f"{price:.2f}: stale call or wrong symbol"]
    ref = entry or price
    if stop >= ref:
        return 0.0, ["stop-loss is not below entry: invalid call"]
    if price <= stop:
        return 0.0, [f"price {price:.2f} already at or below the stop"]
    if target is not None and price >= target:
        return 0.0, [f"price {price:.2f} already at or above the target"]
    if target is None:
        s = 4.0
        why.append("no target given")
    else:
        rr = (target - ref) / (ref - stop)
        s = 8.0 if rr >= 2 else 6.5 if rr >= 1.5 else 4.5 if rr >= 1 else 2.0
        why.append(f"risk:reward about 1:{rr:.1f}")
    if entry:
        drift = (price - entry) / entry
        if drift > 0.03:
            s -= 2
            why.append(f"price already {drift * 100:.1f}% above entry")
        elif drift > 0.01:
            s -= 1
            why.append(f"price {drift * 100:.1f}% above entry")
    return _clamp(s), why


def score_event(hist, earnings_days):
    s, why = 8.0, []
    if earnings_days is not None and 0 <= earnings_days <= 7:
        s = 3.0 if earnings_days <= 3 else 5.0
        why.append(f"earnings in {earnings_days} day(s)")
    vol = float(hist["Close"].pct_change().tail(20).std() * np.sqrt(252))
    if vol > 0.60:
        s -= 2
    elif vol > 0.40:
        s -= 1
    why.append(f"20-day annualised volatility {vol * 100:.0f}%")
    return _clamp(s), why


def score_sentiment(sent):
    if sent is None:
        return 5.0, ["no sentiment data (neutral)"]
    return _clamp(5 + 5 * sent), [f"headline sentiment {sent:+.2f} (FinBERT)"]


def score_tip(tip, data, sentiment, raw_text):
    hist = data["hist"]
    price = float(hist["Close"].iloc[-1])
    candle_score, candle_reasons, candle_patterns = score_candles(hist)
    parts = {
        "trend": score_trend(hist),
        "rsi": score_rsi(hist),
        "candles": (candle_score, candle_reasons),
        "valuation": score_valuation(data["info"]),
        "liquidity": score_liquidity(hist),
        "trade": score_trade(tip, price),
        "event": score_event(hist, data["earnings_days"]),
        "sentiment": score_sentiment(sentiment),
    }
    flags = [p for p in RED_FLAGS if re.search(p, raw_text, re.I)]
    overall = sum(WEIGHTS[k] * parts[k][0] for k in parts) - 1.5 * len(flags)
    capped = False
    if tip.get("stop") is None:
        if overall > 5:
            overall = 5.0
        parts["trade"][1].append("overall score capped at 5 because no stop-loss was provided")
    if parts["liquidity"][0] <= 3 or len(flags) >= 2:
        if overall > 4:
            overall, capped = 4.0, True
    overall = round(_clamp(overall, 1, 10), 1)
    verdict = "looks reasonable" if overall >= 7.5 else "mixed" if overall >= 5 else "weak / high risk"
    return {"overall": overall, "verdict": verdict, "parts": parts, "flags": flags,
            "capped": capped, "price": price, "candle_patterns": candle_patterns}


def format_message(tip, res, symbol):
    lines = [f"{symbol}  |  score {res['overall']}/10 ({res['verdict']})",
             f"Tip: {tip['side']} entry={tip['entry']} target={tip['target']} stop={tip['stop']}",
             f"Price now: {res['price']:.2f}", ""]
    for k, (sc, why) in res["parts"].items():
        if k == "candles":
            continue
        lines.append(f"- {k} {sc:.1f}: " + "; ".join(why))
    candle_score, candle_reasons = res["parts"]["candles"]
    lines.append(f"Candles: {candle_score:.1f}/10; " + "; ".join(candle_reasons))
    if res["flags"]:
        lines.append(f"- RED FLAGS: {len(res['flags'])} hype phrase(s) in the message")
    if res["capped"]:
        lines.append("- Score capped at 4: thin liquidity or multiple red flags")
    lines += ["", "Candlestick patterns are pattern/risk context, not a prediction.",
              "A summary of risk factors, not a prediction or advice."]
    return "\n".join(lines)