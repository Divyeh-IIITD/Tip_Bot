"""Offline checks (no network, no GPU): python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from scoring import score_tip  # noqa: E402
from tipparser import _clean, regex_parse  # noqa: E402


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
        hyped = score_tip(tip, data, 0.3, "SURE SHOT jackpot guaranteed multibagger")
        self.assertLessEqual(hyped["overall"], 4)
        thin = score_tip(tip, {**data, "hist": fake_hist(volume=500)}, 0.3, "Buy X")
        self.assertLessEqual(thin["overall"], 4)

    def test_invalid_stop(self):
        h = fake_hist()
        p = float(h["Close"].iloc[-1])
        data = {"hist": h, "info": {}, "earnings_days": None, "headlines": []}
        tip = {"ticker": "X", "side": "BUY", "instrument": "equity", "entry": p, "target": p * 1.05, "stop": p * 1.02}
        self.assertEqual(score_tip(tip, data, None, "Buy X")["parts"]["trade"][0], 0.0)


    def test_far_entry_flagged(self):
        h = fake_hist()
        p = float(h["Close"].iloc[-1])
        data = {"hist": h, "info": {}, "earnings_days": None, "headlines": []}
        tip = {"ticker": "X", "side": "BUY", "instrument": "equity", "entry": p * 2, "target": p * 2.1, "stop": p * 1.9}
        self.assertEqual(score_tip(tip, data, None, "Buy X")["parts"]["trade"][0], 0.0)

    def test_missing_entry_uses_price(self):
        h = fake_hist()
        p = float(h["Close"].iloc[-1])
        data = {"hist": h, "info": {}, "earnings_days": None, "headlines": []}
        tip = {"ticker": "X", "side": "BUY", "instrument": "equity", "entry": None, "target": p * 1.06, "stop": p * 0.97}
        sc, why = score_tip(tip, data, None, "Buy X")["parts"]["trade"]
        self.assertNotIn("nan", " ".join(why))


if __name__ == "__main__":
    unittest.main()