"""Daily candle heuristics; thresholds are tunable assumptions, not validated predictions."""
from datetime import datetime, time, timedelta, timezone

import numpy as np

MARKET_TIMEZONE = timezone(timedelta(hours=5, minutes=30))
MARKET_OPEN = time(9, 15)
MARKET_CLOSE = time(15, 30)

DOJI_BODY_RANGE_MAX = 0.10
HAMMER_LOWER_WICK_BODY_MIN = 2.0
HAMMER_UPPER_WICK_BODY_MAX = 1.0
HAMMER_BODY_LOW_RANGE_MIN = 0.60
STAR_UPPER_WICK_BODY_MIN = 2.0
STAR_LOWER_WICK_BODY_MAX = 1.0
STAR_BODY_HIGH_RANGE_MAX = 0.40
ENGULFING_BODY_RANGE_MIN = 0.20
STAR_LARGE_BODY_RANGE_MIN = 0.50
STAR_SMALL_BODY_RANGE_MAX = 0.30
MARUBOZU_BODY_RANGE_MIN = 0.90
MARUBOZU_WICK_RANGE_MAX = 0.05
GAP_MIN_CLOSE_FRACTION = 0.005
VOLUME_CONFIRMATION_MULTIPLE = 1.5
LOCATION_EDGE_FRACTION = 0.10
UNCONFIRMED_PATTERN_SCORE = 0.75
CONFIRMED_PATTERN_SCORE = 1.5
MAX_PATTERN_SCORE_ADJUSTMENT = 3.0


def _market_date(value):
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is not None:
        value = value.astimezone(MARKET_TIMEZONE)
    return value.date()


def completed_daily_history(hist, now):
    """Return history without future rows or today's unfinished candle during market hours."""
    dates = [_market_date(value) for value in hist.index]
    keep = [i for i, day in enumerate(dates) if day is None or day <= now.date()]
    completed = hist.iloc[keep]
    reasons = []
    if len(keep) < len(hist):
        reasons.append("future-dated daily candles ignored")

    last_date = _market_date(completed.index[-1]) if len(completed) else None
    if last_date == now.date() and MARKET_OPEN <= now.timetz().replace(tzinfo=None) < MARKET_CLOSE:
        completed = completed.iloc[:-1]
        reasons.append("today's still-forming candle ignored during market hours")
    return completed, reasons


def _candle(row):
    """Read valid OHLC values and calculate body and wick lengths."""
    try:
        opening, high, low, close = (float(row[key]) for key in ("Open", "High", "Low", "Close"))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(np.isfinite(value) for value in (opening, high, low, close)):
        return None
    if high < low or high < max(opening, close) or low > min(opening, close):
        return None
    candle_range = high - low
    if candle_range <= 0:
        return None
    body_high, body_low = max(opening, close), min(opening, close)
    return {
        "open": opening,
        "high": high,
        "low": low,
        "close": close,
        "range": candle_range,
        "body": abs(close - opening),
        "body_high": body_high,
        "body_low": body_low,
        "upper_wick": high - body_high,
        "lower_wick": body_low - low,
    }


def _is_doji(candle):
    """Doji: body is at most 10% of the full high-low range."""
    return candle["body"] / candle["range"] <= DOJI_BODY_RANGE_MAX


def _hammer_shape(candle):
    """Hammer shape: lower wick >=2x body, upper wick <=1x body, body starts in top 40%."""
    body = candle["body"]
    return (
        body > 0
        and candle["lower_wick"] >= HAMMER_LOWER_WICK_BODY_MIN * body
        and candle["upper_wick"] <= HAMMER_UPPER_WICK_BODY_MAX * body
        and candle["body_low"] >= candle["low"] + HAMMER_BODY_LOW_RANGE_MIN * candle["range"]
    )


def _star_shape(candle):
    """Star shape: upper wick >=2x body, lower wick <=1x body, body ends in bottom 40%."""
    body = candle["body"]
    return (
        body > 0
        and candle["upper_wick"] >= STAR_UPPER_WICK_BODY_MIN * body
        and candle["lower_wick"] <= STAR_LOWER_WICK_BODY_MAX * body
        and candle["body_high"] <= candle["low"] + STAR_BODY_HIGH_RANGE_MAX * candle["range"]
    )


def _is_bullish_engulfing(previous, current):
    """Bullish engulfing: bearish prior body; bullish current body covers it; each body >=20% of range."""
    return (
        previous["close"] < previous["open"]
        and current["close"] > current["open"]
        and current["open"] <= previous["close"]
        and current["close"] >= previous["open"]
        and previous["body"] / previous["range"] >= ENGULFING_BODY_RANGE_MIN
        and current["body"] / current["range"] >= ENGULFING_BODY_RANGE_MIN
    )


def _is_bearish_engulfing(previous, current):
    """Bearish engulfing: bullish prior body; bearish current body covers it; each body >=20% of range."""
    return (
        previous["close"] > previous["open"]
        and current["close"] < current["open"]
        and current["open"] >= previous["close"]
        and current["close"] <= previous["open"]
        and previous["body"] / previous["range"] >= ENGULFING_BODY_RANGE_MIN
        and current["body"] / current["range"] >= ENGULFING_BODY_RANGE_MIN
    )


def _is_morning_star(first, middle, last):
    """Morning star: large bearish first, small lower-close middle, then bullish close past the first body's midpoint."""
    return (
        first["close"] < first["open"]
        and first["body"] / first["range"] >= STAR_LARGE_BODY_RANGE_MIN
        and middle["body"] / middle["range"] <= STAR_SMALL_BODY_RANGE_MAX
        and middle["close"] < first["close"]
        and last["close"] > last["open"]
        and last["body"] / last["range"] >= STAR_LARGE_BODY_RANGE_MIN
        and last["close"] >= (first["open"] + first["close"]) / 2
    )


def _is_evening_star(first, middle, last):
    """Evening star: large bullish first, small higher-close middle, then bearish close past the first body's midpoint."""
    return (
        first["close"] > first["open"]
        and first["body"] / first["range"] >= STAR_LARGE_BODY_RANGE_MIN
        and middle["body"] / middle["range"] <= STAR_SMALL_BODY_RANGE_MAX
        and middle["close"] > first["close"]
        and last["close"] < last["open"]
        and last["body"] / last["range"] >= STAR_LARGE_BODY_RANGE_MIN
        and last["close"] <= (first["open"] + first["close"]) / 2
    )


def _marubozu_direction(candle):
    """Marubozu: body >=90% of range, with each wick <=5%; returns bullish/bearish direction."""
    if (
        candle["body"] / candle["range"] < MARUBOZU_BODY_RANGE_MIN
        or candle["upper_wick"] > MARUBOZU_WICK_RANGE_MAX * candle["range"]
        or candle["lower_wick"] > MARUBOZU_WICK_RANGE_MAX * candle["range"]
    ):
        return 0
    return 1 if candle["close"] > candle["open"] else -1 if candle["close"] < candle["open"] else 0


def _is_inside_bar(previous, current):
    """Inside bar: current high is below prior high and current low is above prior low."""
    return current["high"] < previous["high"] and current["low"] > previous["low"]


def _is_outside_bar(previous, current):
    """Outside bar: current high is above prior high and current low is below prior low."""
    return current["high"] > previous["high"] and current["low"] < previous["low"]


def _gap_direction(previous, current):
    """Gap: current open is at least 0.5% above/below the previous close."""
    if current["open"] >= previous["close"] * (1 + GAP_MIN_CLOSE_FRACTION):
        return 1
    if current["open"] <= previous["close"] * (1 - GAP_MIN_CLOSE_FRACTION):
        return -1
    return 0


def _trend_context(history):
    """Compare the previous five-close average with the previous ten-close average."""
    previous = history.iloc[:-3]
    if "Close" not in previous or len(previous) < 10:
        return None
    closes = previous["Close"].dropna().to_numpy(dtype=float)
    if len(closes) < 10:
        return None
    average_5 = float(np.mean(closes[-5:]))
    average_10 = float(np.mean(closes[-10:]))
    if average_5 < average_10:
        return "down"
    if average_5 > average_10:
        return "up"
    return "sideways"


def _location_context(history, close):
    """Classify the last close against the preceding 20-day high-low range."""
    previous = history.iloc[:-1].tail(20)
    if len(previous) < 20 or not {"High", "Low"}.issubset(previous.columns):
        return None
    high = float(previous["High"].max())
    low = float(previous["Low"].min())
    span = high - low
    if not np.isfinite(span) or span <= 0:
        return None
    if close - low <= LOCATION_EDGE_FRACTION * span:
        return "near 20-day support"
    if high - close <= LOCATION_EDGE_FRACTION * span:
        return "near 20-day resistance"
    return "away from 20-day edges"


def _volume_confirmed(history):
    """Confirm when the latest volume is >=1.5x the mean of the prior 20 daily volumes."""
    if "Volume" not in history or len(history) < 21:
        return False
    previous = history["Volume"].iloc[:-1].tail(20).dropna().to_numpy(dtype=float)
    if len(previous) < 20:
        return False
    latest = float(history["Volume"].iloc[-1])
    average = float(np.mean(previous))
    return np.isfinite(latest) and np.isfinite(average) and average > 0 and latest >= VOLUME_CONFIRMATION_MULTIPLE * average


def _find_patterns(history, trend):
    rows = [_candle(row) for _, row in history.tail(3).iterrows()]
    patterns = []

    def add(name, direction):
        patterns.append((name, direction))

    last = rows[-1] if rows else None
    if last:
        if _is_doji(last):
            add("doji", 0)
        if _hammer_shape(last):
            if trend == "up":
                add("hanging man", -1)
            else:
                add("hammer", 1)
        if _star_shape(last):
            if trend == "down":
                add("inverted hammer", 1)
            else:
                add("shooting star", -1)
        marubozu = _marubozu_direction(last)
        if marubozu:
            add("bullish marubozu" if marubozu > 0 else "bearish marubozu", marubozu)

    if len(rows) >= 2 and rows[-2] and last:
        previous = rows[-2]
        if _is_bullish_engulfing(previous, last):
            add("bullish engulfing", 1)
        if _is_bearish_engulfing(previous, last):
            add("bearish engulfing", -1)
        if _is_inside_bar(previous, last):
            add("inside bar", 0)
        if _is_outside_bar(previous, last):
            add("outside bar", 0)
        gap = _gap_direction(previous, last)
        if gap:
            add("gap up" if gap > 0 else "gap down", gap)

    if len(rows) == 3 and all(rows):
        first, middle, last = rows
        if _is_morning_star(first, middle, last):
            add("morning star", 1)
        if _is_evening_star(first, middle, last):
            add("evening star", -1)
    return patterns


def score_candles(hist, now=None):
    """Return (score, plain-English reasons, detected pattern names) for daily candles."""
    if hist is None or hist.empty or not {"Open", "High", "Low", "Close"}.issubset(hist.columns):
        return 5.0, ["daily OHLC data unavailable (neutral)"], []

    if now is None:
        now = datetime.now(MARKET_TIMEZONE)
    completed, dropped_reasons = completed_daily_history(hist, now)
    if completed.empty:
        return 5.0, ["no completed daily candles available (neutral)"] + dropped_reasons, []

    trend = _trend_context(completed)
    found = _find_patterns(completed, trend)
    if not found:
        return 5.0, ["no candlestick pattern detected (neutral)"] + dropped_reasons, []

    latest = _candle(completed.iloc[-1])
    confirmed = _volume_confirmed(completed)
    location = _location_context(completed, latest["close"]) if latest else None
    trend_text = {
        "down": "after 5-day decline",
        "up": "after 5-day rally",
        "sideways": "after sideways action",
    }.get(trend, "trend context unavailable")
    volume_text = "volume confirmed" if confirmed else "unconfirmed by volume"
    location_text = location or "20-day location unavailable"
    step = CONFIRMED_PATTERN_SCORE if confirmed else UNCONFIRMED_PATTERN_SCORE
    adjustment = sum(direction * step for _, direction in found)
    adjustment = max(-MAX_PATTERN_SCORE_ADJUSTMENT, min(MAX_PATTERN_SCORE_ADJUSTMENT, adjustment))

    reasons = [
        f"{name} ({volume_text}, {trend_text}, {location_text})"
        for name, _ in found
    ]
    reasons.extend(dropped_reasons)
    return max(0.0, min(10.0, 5.0 + adjustment)), reasons, [name for name, _ in found]
