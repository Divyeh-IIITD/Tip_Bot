# tipscore v1

Reads Telegram channels, scores each **equity BUY** tip 1-10, and sends the breakdown to your own Saved Messages.
Options, futures and sell calls are skipped in v1. The score summarises risk factors. It does not predict returns.

## Setup (Windows, RTX 4060)

1. **Python version.** You have 3.14.9. Several ML packages (torch, transformers) may not ship 3.14 wheels yet.
   Safest is to install Python 3.12 alongside it and use that for this project:
   `py -3.12 -m venv .venv`  then  `.venv\Scripts\activate`
   (If you prefer 3.14, try it, and drop to 3.12 if `pip install torch` fails.)
2. **Install packages:** `pip install -r requirements.txt`
3. **Install torch with CUDA** using the selector at https://pytorch.org/get-started/locally/ (pick Windows, Pip, CUDA).
   Check it works: `python -c "import torch; print(torch.cuda.is_available())"` should print True.
4. **Install Ollama** from https://ollama.com, then: `ollama pull llama3.1:8b`
   Keep it at 4k context so it fits in 8 GB alongside FinBERT.
5. **Telegram keys:** log in at https://my.telegram.org, open "API development tools", create an app.
   Copy `config.example.toml` to `config.toml` and fill in `api_id`, `api_hash` and your channels.
   Set `read_saved_messages = true` under `[telegram]` to also read tips forwarded or pasted into Saved Messages.
   Keep this file private. Don't paste the keys anywhere.

## Run

- Test without Telegram: `python main.py --text "BUY RELIANCE above 2900 target 2950 SL 2870"`
- Start the bot: `python main.py` (first run asks for your phone number and the login code)
- Check outcomes later: `python review.py`
- Offline unit tests: `python -m unittest discover tests`

Plug the laptop in and use performance mode. Models load on the first tip, so expect a short delay.

## How the score works

Eight components are weighted together. Each component is scored 0-10 and includes plain-English
reasons:

| Component | Weight | What it checks |
|---|---:|---|
| Trend | 15% | Price against its 50- and 200-day averages |
| RSI | 10% | Wilder RSI(14), its five-session direction, and the thresholds below |
| Candles | 10% | Daily candle patterns, recent trend, 20-day location, and volume |
| Valuation | 10% | P/E, debt, growth, and profit margin |
| Liquidity | 15% | Average daily turnover |
| Trade | 20% | Risk:reward, stop validity, and drift from entry |
| Event | 10% | Earnings proximity and recent volatility |
| Sentiment | 10% | Headline sentiment from FinBERT |

### RSI thresholds

The base RSI score is adjusted by `+1` if RSI rose or `-1` if it fell over the last five sessions,
then clamped to 0-10:

| Latest RSI | Base score | Reason |
|---|---:|---|
| Below 30 | 4 | Oversold, falling-knife risk |
| 30 to below 40 | 6 | Near the low end of the range |
| 40 to below 55 | 6 | Neutral range |
| 55 to below 68 | 8 | Healthy momentum |
| 68 to 75 | 5 | Stretched |
| Above 75 | 2 | Overbought, chasing risk |

The boundary convention is deliberate: 55 enters the healthy-momentum range, and 68 enters the
stretched range.

### Daily candle patterns

The analyser checks doji, hammer, shooting star, inverted hammer, bullish/bearish engulfing,
morning/evening star, bullish/bearish marubozu, inside/outside bar, and gap up/down. Its tunable
heuristic thresholds are assumptions, not validated facts or predictions:

- Doji: body is at most 10% of the candle's high-low range.
- Hammer: lower wick is at least 2x the body, upper wick at most 1x, and body starts in the top
  40% of the range. A similar shape after a rally is labelled a hanging-man warning.
- Shooting-star/inverted-hammer shape: upper wick is at least 2x the body, lower wick at most 1x,
  and body ends in the bottom 40%. It is an inverted hammer after a decline, otherwise a shooting star.
- Engulfing: opposite-color current and previous bodies, with the current body covering the
  previous body's open-close range; both bodies are at least 20% of their full candle ranges.
- Morning/evening star: first and last bodies are at least 50% of their ranges, the middle body is at
  most 30% and closes below/above the first close, and the final close crosses the first body's
  midpoint in the reversal direction.
- Marubozu: body is at least 90% of the range and each wick at most 5%.
- Inside/outside bar: current high and low are both strictly inside/outside the previous candle.
- Gap up/down: current open differs from the previous close by at least 0.5%.

The output also shows the prior five-close average versus the ten-close average, whether price is
within 10% of the previous 20-day high/low range, and whether volume is at least 1.5x its previous
20-day average. Volume confirmation increases a directional candle adjustment to 1.5 points;
unconfirmed patterns adjust by 0.75 points each. The combined candle adjustment is capped at 3
points in either direction. A hammer after a rally is treated differently from one after a decline.
These patterns provide pattern/risk context, not a prediction.

Only completed daily candles are used for RSI and candle patterns. If today's candle is still
forming during Indian market hours (09:15-15:30 IST), it is ignored and the message says so.

Hype phrases ("sure shot", "guaranteed") subtract 1.5 points each. A missing stop-loss caps the
overall score at 5. Thin liquidity or two or more red flags cap it at 4. Caps are applied after the
weighted score and red-flag penalties.

The LLM's numbers are only accepted if they literally appear in the message. If Ollama is down,
a regex parser takes over.

## Limits to keep in mind

- Yahoo Finance data for Indian stocks can be delayed or incomplete. Missing data is scored neutral, and the message says so.
- `review.py` uses daily highs/lows, so a day that touches both target and stop is marked "ambiguous".
- Don't trust the score, or automate anything on it, until `review.py` shows high-score tips doing clearly
  better than low-score ones across many tips.
- Use a read-only approach with your own Telegram account and respect each channel's rules and Telegram's API terms.
- Not financial advice.
