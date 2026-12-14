"""Offline tests for daily candlestick detection and context."""
import os
import sys
import unittest
from datetime import date, datetime, time, timedelta, timezone

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from candles import score_candles  # noqa: E402
from scoring import format_message, score_tip  # noqa: E402


def row(opening, high, low, close, volume=100):
    return {"Open": opening, "High": high, "Low": low, "Close": close, "Volume": volume}


def history(pattern_rows=(), trend="sideways", last_volume=200):
    rows = []
    for i in range(30):
        if trend == "up":
            close = 91 + i * 0.3
            opening = close - 0.4
        elif trend == "down":
            close = 109 - i * 0.3
            opening = close + 0.4
        else:
            opening, close = 99.8, 100.2
        rows.append(row(opening, max(opening, close) + 0.3,
                        min(opening, close) - 0.3, close))
    rows.extend(pattern_rows)
    rows[-1]["Volume"] = last_volume
    return pd.DataFrame(rows)


class CandleTests(unittest.TestCase):
    def test_each_pattern_and_a_similar_non_example(self):
        cases = {
            "doji": ([], [row(100, 102, 98, 100.1)], "sideways",
                     [row(100, 102, 98, 101.5)], "sideways"),
            "hammer": ([], [row(100, 101.2, 97.8, 101)], "down",
                       [row(100, 101.2, 98.8, 101)], "down"),
            "shooting star": ([], [row(101, 103.5, 99.8, 100)], "up",
                              [row(101, 102.2, 99.8, 100)], "up"),
            "inverted hammer": ([], [row(101, 103.5, 99.8, 100)], "down",
                                [row(101, 102.2, 99.8, 100)], "down"),
            "bullish engulfing": (
                [], [row(101, 101.2, 99.8, 100), row(99.5, 102, 99.3, 101.5)], "down",
                [row(101, 101.2, 99.8, 100), row(100.2, 102, 99.8, 101.5)], "down",
            ),
            "bearish engulfing": (
                [], [row(100, 101.2, 99.8, 101), row(101.5, 101.7, 99, 99.5)], "up",
                [row(100, 101.2, 99.8, 101), row(100.8, 101.7, 99, 99.5)], "up",
            ),
            "morning star": (
                [], [row(103, 104, 99.5, 100), row(99.5, 100, 99, 99.6),
                     row(99.4, 103, 99.2, 102.5)], "down",
                [row(103, 104, 99.5, 100), row(99.5, 100, 99, 99.6),
                 row(99.4, 103, 99.2, 101)], "down",
            ),
            "evening star": (
                [], [row(100, 103.5, 99.5, 103), row(103.2, 104, 103, 103.3),
                     row(103.5, 103.7, 100, 100.2)], "up",
                [row(100, 103.5, 99.5, 103), row(103.2, 104, 103, 103.3),
                 row(103.5, 103.7, 100, 102)], "up",
            ),
            "bullish marubozu": ([], [row(100, 103.05, 99.95, 103)], "sideways",
                                 [row(100, 103.2, 99.8, 103)], "sideways"),
            "bearish marubozu": ([], [row(103, 103.05, 99.95, 100)], "sideways",
                                 [row(103, 103.2, 99.8, 100)], "sideways"),
            "inside bar": ([row(100, 102, 98, 101)], [row(99.5, 101, 99, 100.5)], "sideways",
                           [row(99.5, 102, 99, 100.5)], "sideways"),
            "outside bar": ([row(100, 102, 98, 101)], [row(99, 103, 97, 101.5)], "sideways",
                            [row(99, 102, 98, 101.5)], "sideways"),
            "gap up": ([row(101, 101.2, 99.8, 100)], [row(100.6, 102, 100.6, 101.5)], "sideways",
                       [row(100.2, 102, 100, 101.5)], "sideways"),
            "gap down": ([row(99, 100.2, 98.8, 100)], [row(99.4, 99.4, 98.5, 99)], "sideways",
                         [row(99.8, 100, 98.5, 99)], "sideways"),
        }

        for name, (prefix, positive, positive_trend, negative, negative_trend) in cases.items():
            with self.subTest(pattern=name, example="positive"):
                _, _, found = score_candles(history(prefix + positive, positive_trend))
                self.assertIn(name, found)
            with self.subTest(pattern=name, example="negative"):
                _, _, found = score_candles(history(prefix + negative, negative_trend))
                self.assertNotIn(name, found)

    def test_hammer_shape_changes_meaning_with_prior_trend(self):
        hammer = [row(100, 101.2, 97.8, 101)]
        bullish_score, bullish_reasons, bullish_patterns = score_candles(
            history(hammer, "down")
        )
        bearish_score, bearish_reasons, bearish_patterns = score_candles(
            history(hammer, "up")
        )

        self.assertIn("hammer", bullish_patterns)
        self.assertGreater(bullish_score, 5)
        self.assertIn("after 5-day decline", bullish_reasons[0])
        self.assertIn("hanging man", bearish_patterns)
        self.assertLess(bearish_score, 5)
        self.assertIn("after 5-day rally", bearish_reasons[0])

    def test_detected_pattern_and_context_appear_in_message(self):
        hist = history([row(100, 101.2, 97.8, 101)], "down")
        price = float(hist["Close"].iloc[-1])
        tip = {"ticker": "X", "side": "BUY", "entry": price,
               "target": price * 1.05, "stop": price * 0.97}
        data = {"hist": hist, "info": {}, "earnings_days": None, "headlines": []}

        message = format_message(tip, score_tip(tip, data, None, "BUY X"), "X")

        self.assertIn("Candles: ", message)
        self.assertIn("hammer (volume confirmed, after 5-day decline", message)
        self.assertIn("pattern/risk context, not a prediction", message)

    def test_flat_candles_do_not_crash_and_no_pattern_is_neutral(self):
        flat = pd.DataFrame({
            "Open": [100.0] * 25, "High": [100.0] * 25, "Low": [100.0] * 25,
            "Close": [100.0] * 25, "Volume": [100.0] * 25,
        })

        score, reasons, patterns = score_candles(flat)

        self.assertEqual(score, 5.0)
        self.assertEqual(patterns, [])
        self.assertIn("neutral", reasons[0])

    def test_volume_confirmation_and_unconfirmed_pattern_effect(self):
        pattern = [row(100, 103.05, 99.95, 103)]
        confirmed_score, confirmed_reasons, _ = score_candles(
            history(pattern, last_volume=200)
        )
        unconfirmed_score, unconfirmed_reasons, _ = score_candles(
            history(pattern, last_volume=100)
        )

        self.assertGreater(confirmed_score, 5)
        self.assertLessEqual(abs(unconfirmed_score - 5), 1.5)
        self.assertIn("volume confirmed", confirmed_reasons[0])
        self.assertIn("unconfirmed by volume", unconfirmed_reasons[0])

    def test_forming_candle_is_dropped_during_market_hours(self):
        today = date.today()
        frame = history([row(100, 102, 98, 100.1)])
        frame.index = pd.date_range(end=pd.Timestamp(today), periods=len(frame), freq="D")
        now = datetime.combine(today, time(10, 0), timezone(timedelta(hours=5, minutes=30)))

        _, reasons, patterns = score_candles(frame, now=now)

        self.assertNotIn("doji", patterns)
        self.assertIn("today's still-forming candle ignored during market hours", reasons)


if __name__ == "__main__":
    unittest.main()
