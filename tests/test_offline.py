"""Offline checks (no network, no GPU): python -m unittest discover tests"""
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from datetime import date, datetime, time, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import store  # noqa: E402
from market import DEFAULT_ALIASES  # noqa: E402
from scoring import WEIGHTS, format_message, rsi, score_rsi, score_tip, score_trend  # noqa: E402
from tipparser import _clean, parse_tip, regex_parse  # noqa: E402


def fake_hist(n=260, start=100.0, drift=0.001, vol=0.01, volume=2_000_000, seed=1):
    rng = np.random.default_rng(seed)
    close = start * np.cumprod(1 + rng.normal(drift, vol, n))
    return pd.DataFrame({"Close": close, "High": close * 1.01, "Low": close * 0.99,
                         "Volume": np.full(n, volume)})


class Tests(unittest.TestCase):
    def test_regex(self):
        t = regex_parse("BUY RELIANCE above 2900 target 2950 SL 2870")
        self.assertEqual((t["ticker"], t["side"], t["entry"], t["target"], t["stop"]),
                         ("RELIANCE", "BUY", 2900.0, 2950.0, 2870.0))
        self.assertEqual(regex_parse("BUY NIFTY 24000 CE at 120 sl 90")["instrument"], "option")
        self.assertIsNone(regex_parse("market is closed today"))

    def test_company_name_alias_resolves_to_exchange_symbol(self):
        self.assertEqual(DEFAULT_ALIASES["MOTILALOSWAL"], "MOTILALOFS")

    def test_positional_signal_with_point_targets(self):
        text = (
            "POSITIONAL TRADE\n\nENRIN\nLooks Good ABOVE 3355\n\n"
            "SL 3305\nTargets 25-30-40-50-60-70 points from entry"
        )
        tip = regex_parse(text)
        self.assertEqual(
            (tip["ticker"], tip["side"], tip["entry"], tip["target"], tip["stop"]),
            ("ENRIN", "BUY", 3355.0, 3380.0, 3305.0),
        )
        self.assertEqual(parse_tip(text, {}), tip)
        self.assertIsNone(regex_parse("POSITIONAL TRADE\n\nENRIN\nLooks Good BELOW 3355"))

    def test_hallucinated_numbers_dropped(self):
        d = {"is_tip": True, "ticker": "TCS", "side": "BUY", "instrument": "equity",
             "entry": 4000, "target": 4100, "stop": 3950}
        t = _clean(d, "Buy TCS at 4000 stoploss 3950")
        self.assertEqual((t["entry"], t["target"], t["stop"]), (4000.0, None, 3950.0))

    def test_score_ranges_and_caps(self):
        h = fake_hist()
        p = float(h["Close"].iloc[-1])
        data = {"hist": h, "info": {}, "earnings_days": None, "headlines": []}
        tip = {"ticker": "X", "side": "BUY", "instrument": "equity",
               "entry": p, "target": p * 1.06, "stop": p * 0.97}
        res = score_tip(tip, data, 0.3, "Buy X, good setup")
        self.assertTrue(1 <= res["overall"] <= 10)
        self.assertEqual(set(res["parts"]), set(WEIGHTS))
        hyped = score_tip(tip, data, 0.3, "SURE SHOT jackpot")
        self.assertLessEqual(hyped["overall"], 4)
        thin = score_tip(tip, {**data, "hist": fake_hist(volume=500)}, 0.3, "Buy X")
        self.assertEqual(thin["overall"], 4)

    def test_invalid_stop(self):
        h = fake_hist()
        p = float(h["Close"].iloc[-1])
        data = {"hist": h, "info": {}, "earnings_days": None, "headlines": []}
        tip = {"ticker": "X", "side": "BUY", "instrument": "equity", "entry": p, "target": p * 1.05, "stop": p * 1.02}
        self.assertEqual(score_tip(tip, data, None, "Buy X")["parts"]["trade"][0], 0.0)

    def test_missing_stop_caps_overall_score(self):
        h = fake_hist()
        p = float(h["Close"].iloc[-1])
        data = {"hist": h, "info": {}, "earnings_days": None, "headlines": []}
        tip = {"ticker": "X", "side": "BUY", "instrument": "equity",
               "entry": p, "target": p * 1.06, "stop": None}

        res = score_tip(tip, data, 0.3, "Buy X, good setup")

        self.assertEqual(res["overall"], 5)
        message = format_message(tip, res, "X")
        self.assertIn("overall score capped at 5 because no stop-loss was provided", message)
        self.assertEqual(set(res["parts"]), set(WEIGHTS))

    def test_weights_and_eight_component_message(self):
        self.assertEqual(sum(WEIGHTS.values()), 1.0)
        h = fake_hist()
        p = float(h["Close"].iloc[-1])
        data = {"hist": h, "info": {}, "earnings_days": None, "headlines": []}
        tip = {"ticker": "X", "side": "BUY", "instrument": "equity",
               "entry": p, "target": p * 1.06, "stop": p * 0.97}
        message = format_message(tip, score_tip(tip, data, 0.3, "Buy X"), "X")

        for component in WEIGHTS:
            if component == "candles":
                self.assertIn("Candles: 5.0/10;", message)
            else:
                self.assertIn(f"- {component} ", message)
        self.assertIn("pattern/risk context, not a prediction", message)

    def test_new_component_scores_are_saved_without_touching_project_database(self):
        h = fake_hist()
        p = float(h["Close"].iloc[-1])
        data = {"hist": h, "info": {}, "earnings_days": None, "headlines": []}
        tip = {"ticker": "X", "side": "BUY", "instrument": "equity",
               "entry": p, "target": p * 1.06, "stop": p * 0.97}
        result = score_tip(tip, data, 0.3, "Buy X")

        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "test_tips.db")
            with patch.object(store, "DB", db_path):
                original_conn = store._conn

                @contextmanager
                def closing_connection():
                    connection = original_conn()
                    try:
                        yield connection
                    finally:
                        connection.commit()
                        connection.close()

                with patch.object(store, "_conn", closing_connection):
                    store.log_tip("test-channel", "Buy X", tip, "X.NS", result)
                    connection = sqlite3.connect(db_path)
                    try:
                        breakdown = json.loads(connection.execute(
                            "SELECT breakdown FROM tips ORDER BY id LIMIT 1"
                        ).fetchone()[0])
                        connection.execute(
                            "INSERT INTO tips(ts,channel,raw,ticker,ysym,side,price_at_tip,score,breakdown) "
                            "VALUES(?,?,?,?,?,?,?,?,?)",
                            (0, "legacy", "old tip", "X", "X.NS", "BUY", 100, 5,
                             json.dumps({"trend": 5})),
                        )
                        connection.commit()
                    finally:
                        connection.close()
                    self.assertEqual(len(store.pending()), 2)

        self.assertIn("rsi", breakdown)
        self.assertIn("candles", breakdown)

    def test_two_red_flags_cap_a_high_eight_component_score(self):
        h = fake_hist()
        p = float(h["Close"].iloc[-1])
        data = {"hist": h, "info": {}, "earnings_days": None, "headlines": []}
        tip = {"ticker": "X", "side": "BUY", "instrument": "equity",
               "entry": p, "target": p * 1.06, "stop": p * 0.97}
        components = (
            ("score_trend", (10.0, [])),
            ("score_rsi", (10.0, [])),
            ("score_candles", (10.0, [], ["bullish engulfing"])),
            ("score_valuation", (10.0, [])),
            ("score_liquidity", (10.0, [])),
            ("score_trade", (10.0, [])),
            ("score_event", (10.0, [])),
            ("score_sentiment", (10.0, [])),
        )

        with ExitStack() as stack:
            for name, result in components:
                stack.enter_context(patch(f"scoring.{name}", return_value=result))
            scored = score_tip(tip, data, 0.0, "guarantee sure shot")

        self.assertEqual(scored["overall"], 4)
        self.assertEqual(set(scored["parts"]), set(WEIGHTS))

    def test_rsi_uses_wilder_smoothing(self):
        self.assertAlmostEqual(rsi(pd.Series([1.0, 2.0, 1.0, 2.0]), n=2), 75.0)

    def test_rsi_component_thresholds_and_trend_separation(self):
        h = fake_hist()
        cases = (
            (25.0, 25.0, 4.0),
            (30.0, 30.0, 6.0),
            (35.0, 35.0, 6.0),
            (40.0, 40.0, 6.0),
            (45.0, 45.0, 6.0),
            (55.0, 55.0, 8.0),
            (60.0, 60.0, 8.0),
            (68.0, 68.0, 5.0),
            (70.0, 70.0, 5.0),
            (75.0, 75.0, 5.0),
            (80.0, 80.0, 2.0),
            (60.0, 55.0, 9.0),
            (60.0, 65.0, 7.0),
        )
        for value, earlier, expected in cases:
            values = np.full(len(h), np.nan)
            values[-6] = earlier
            values[-1] = value
            with self.subTest(rsi=value, earlier=earlier), patch("scoring._rsi_values", return_value=values):
                score, reasons = score_rsi(h)
                self.assertEqual(score, expected)
                direction = "rising" if value > earlier else "falling" if value < earlier else "unchanged"
                self.assertIn(f"RSI {value:.1f}, {direction}", reasons[0])

        _, trend_reasons = score_trend(h)
        self.assertFalse(any("RSI" in reason for reason in trend_reasons))

    def test_rsi_ignores_forming_daily_candle_during_market_hours(self):
        today = date.today()
        closes = np.append(np.arange(100.0, 120.0), 50.0)
        dates = pd.date_range(end=pd.Timestamp(today), periods=len(closes), freq="D")
        hist = pd.DataFrame({"Close": closes}, index=dates)
        now = datetime.combine(today, time(10, 0), timezone(timedelta(hours=5, minutes=30)))

        with patch("scoring._now_ist", return_value=now):
            score, reasons = score_rsi(hist)
            completed_score, _ = score_rsi(hist.iloc[:-1])

        self.assertEqual(score, completed_score)
        self.assertIn("today's still-forming candle ignored during market hours", reasons)


if __name__ == "__main__":
    unittest.main()
