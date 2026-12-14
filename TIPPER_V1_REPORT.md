# Tipper v1: Technical and Pipeline Report

## 1. Executive summary

Tipper v1 is a local Python application that monitors Telegram channels for Indian-equity trading tips, converts each message into structured trade data, enriches it with Yahoo Finance data and optional FinBERT news sentiment, calculates a rules-based risk score from 1 to 10, logs the scored call in SQLite, and sends a human-readable breakdown to Telegram Saved Messages.

The product is a **risk-factor summarizer**, not a price predictor or an automated trading system. Its eight weighted components include Wilder RSI and daily candle-pattern context. In v1, only `BUY` calls for `equity` instruments are scored. Options, futures, sells/shorts, and non-tip messages are skipped.

## 2. Full technology stack

| Layer | Technology | Role |
|---|---|---|
| Language/runtime | Python 3.12 recommended | Application runtime; the README notes that Python 3.14 may not have compatible ML wheels |
| Telegram client | Telethon | Authenticates a user session, subscribes to channel messages, and sends results |
| Tip extraction | Local Ollama HTTP API, default `llama3.1:8b` | Structured JSON extraction from natural-language Telegram messages |
| Parser fallback | Python `re`, `json`, `requests` | Deterministic regex extraction if the LLM is unavailable; JSON validation and anti-hallucination checks |
| Market data | `yfinance` | NSE/BSE price history, company information, earnings calendar, and news |
| Data processing | pandas, NumPy | Historical-series calculations, rolling averages, volatility, and numerical scoring |
| News NLP | Hugging Face Transformers + ProsusAI/finbert | Positive/negative/neutral financial headline classification; GPU via PyTorch CUDA when available |
| Persistence | SQLite via Python `sqlite3` | Tip audit log, score breakdown, and later outcome status |
| Configuration | TOML via `tomllib` | Telegram, LLM, aliases, and review settings |
| Tests | `unittest` | Offline parser and scoring checks |
| Interface | CLI plus Telegram event handler | `python main.py --text ...` for one-shot checks or `python main.py` for the bot |

Runtime dependencies are declared in [requirements.txt](./requirements.txt). PyTorch is intentionally installed separately because the CUDA build depends on the machine.

## 3. Repository component map

| Component | Responsibility |
|---|---|
| [main.py](./main.py) | Configuration loading, end-to-end orchestration, Telegram subscription, filtering, and output |
| [tipparser.py](./tipparser.py) | LLM parser, regex fallback, normalization, and validation |
| [market.py](./market.py) | Yahoo Finance lookup, NSE-first/BSE-fallback selection, fundamentals, headlines, and earnings date |
| [sentiment.py](./sentiment.py) | Lazy FinBERT loading and headline sentiment aggregation |
| [scoring.py](./scoring.py) | Eight component scores, red flags, weighted overall score, verdict, and message formatting |
| [candles.py](./candles.py) | Network-free daily candlestick pattern detection and context |
| [store.py](./store.py) | SQLite schema and CRUD operations for tips and outcomes |
| [review.py](./review.py) | Re-fetches historical data, classifies outcomes, and compares score bands |
| [tests/test_offline.py](./tests/test_offline.py) | Network-free regression tests |
| [config.example.toml](./config.example.toml) | Configuration template |
| [tips.db](./tips.db) | Runtime SQLite database created/updated by the application |
| `tipscore_session.session` | Telethon login session; it should be kept private |

## 4. End-to-end pipeline

### A. Startup and configuration

1. `main.py` loads `config.toml` with `tomllib`.
2. The bot creates a Telethon client using `telegram.api_id` and `telegram.api_hash`.
3. Configured channels are normalized; empty entries are removed.
4. If `read_saved_messages` is enabled, `me` is added as an input source.
5. Results default to `telegram.output = "me"` (Saved Messages).

### B. Message ingestion

1. Telethon receives `NewMessage` events for the configured chats.
2. The raw message text is read from `event.raw_text`.
3. The sender chat is converted into a display name.
4. Messages containing the application footer are ignored. This prevents the bot from processing its own output when input and output overlap.
5. The blocking scoring pipeline runs in a worker thread with `asyncio.to_thread`, so market/ML work does not block the Telegram event loop.

### C. Tip parsing and validation

`parse_tip()` first rejects empty or very short messages.

1. A deterministic regex parser runs immediately and recognizes `BUY`, `LONG`, `SELL`, and `SHORT`, a ticker, and optional entry/target/stop values.
2. The Ollama parser is called with:
   - a system prompt requiring a JSON-only response;
   - a maximum 2,000-character user message;
   - temperature `0`;
   - default model `llama3.1:8b`;
   - default context size `4096`.
3. If the LLM call fails, the regex result is used.
4. LLM output is normalized:
   - ticker is uppercased and `NSE:`/`BSE:` prefixes are removed;
   - side and instrument are constrained to known values;
   - option contracts containing a strike plus `CE`/`PE` are forced to `option`;
   - every numeric value returned by the LLM must literally occur in the original message. This prevents invented entry, target, or stop values.
5. When both parsers agree on the ticker, regex values fill numeric fields that the LLM missed.

### D. v1 eligibility gate

Only records with `instrument == "equity"` and `side == "BUY"` continue. Everything else is logged as skipped and produces no score. This is the main v1 scope boundary.

Before market lookup, the ticker is mapped through built-in aliases plus user aliases from `[aliases]` in `config.toml`. Examples include `MOSL -> MOTILALOFS`, `L&T -> LT`, and `ZOMATO -> ETERNAL`.

### E. Market-data enrichment

`fetch_market()` tries Yahoo Finance symbols in this order:

1. `<ticker>.NS` (NSE)
2. `<ticker>.BO` (BSE)

For each candidate it requests one year of auto-adjusted history at interval `1d`. The candidate is accepted only when it has at least 60 rows after blank close rows are removed. Volume nulls are replaced with zero.

The accepted record contains:

- the selected Yahoo symbol;
- historical OHLCV data;
- Yahoo `info` fundamentals;
- days until the next earnings date, when available;
- extracted news headlines.

If neither exchange has sufficient history, the bot returns a symbol-not-found message and optional Yahoo search suggestions. It does not score or log that call.

### F. Headline sentiment

If headlines exist, `headline_sentiment()` lazily loads `ProsusAI/finbert`. It uses CUDA device 0 when `torch.cuda.is_available()` is true and CPU otherwise. Up to ten headlines are classified.

For every headline, the sentiment value is:

`positive_probability - negative_probability`

The mean is passed to the scorer and lies conceptually in `[-1, 1]`. If the model or ML dependencies are unavailable, sentiment becomes `None` and the sentiment component is neutral rather than fatal.

### G. Eight-part scoring model

Each component is independently clamped to `0..10`. The weighted total is:

| Component | Weight | Inputs |
|---|---:|---|
| Trend | 15% | Price vs 50-day and 200-day averages |
| RSI | 10% | Wilder RSI(14) on completed daily closes and its five-session change |
| Candles | 10% | Daily OHLCV patterns, prior trend, 20-day location, and volume |
| Valuation | 10% | P/E, debt/equity, earnings growth, profit margin |
| Liquidity | 15% | Mean 20-day close × volume turnover |
| Trade quality | 20% | Stop validity, risk/reward, price vs entry, target/stop already hit |
| Event risk | 10% | Earnings proximity and annualized 20-day volatility |
| Sentiment | 10% | FinBERT headline score |

The RSI base score uses these bands: below 30 -> 4; 30 to below 40 -> 6; 40 to below 55 -> 6;
55 to below 68 -> 8; 68 through 75 -> 5; above 75 -> 2. Add 1 when RSI is rising or subtract 1
when falling over five sessions, then clamp the component to `0..10`. The component reason includes
the current RSI and direction. Trend no longer includes RSI, so it is counted once.

The candle analyser examines only the last one to three completed daily candles for doji, hammer,
shooting star, inverted hammer, bullish/bearish engulfing, morning/evening star, bullish/bearish
marubozu, inside/outside bar, and gap up/down. Its tunable pattern definitions are:

- Doji body <=10% of the candle range.
- Hammer lower wick >=2x body, upper wick <=1x body, with the body starting in the top 40% of the
  range. The same shape after a rally is labelled a hanging man.
- Shooting-star/inverted-hammer shape: upper wick >=2x body, lower wick <=1x body, with the body
  ending in the bottom 40%; it is labelled inverted hammer after a decline, otherwise shooting star.
- Engulfing uses opposite-color candles, with the current body covering the previous candle's
  open-close body; both bodies are >=20% of their respective ranges.
- Morning/evening star: first and last bodies >=50% of their ranges, middle body <=30% and closes
  below/above the first close, and last close crosses the first body's midpoint in the reversal direction.
- Marubozu body >=90% of range and each wick <=5%.
- Inside/outside bar uses strict high/low containment or extension.
- Gap up/down requires the current open to differ from the previous close by >=0.5%.

These are heuristic tuning assumptions, not validated market facts. Trend context compares the
previous five-close average with the previous ten-close average. Location checks whether the close
is within 10% of the preceding 20-day high-low range. Volume is confirmed at >=1.5x the preceding
20-day average; otherwise the reason says it is unconfirmed. Directional confirmed patterns adjust
the candle score by 1.5 points and unconfirmed patterns by 0.75 points each, with the total candle
adjustment limited to +/-3. No detected pattern or missing candle data scores neutral 5.

RSI and candle analysis exclude future-dated rows and ignore today's still-forming candle during
Indian market hours (09:15-15:30 IST). The output states that patterns are context for risk, not a
prediction.

Additional adjustments:

- Every matching hype/red-flag phrase subtracts `1.5` points.
- If a tip has no stop-loss, the overall score is capped at `5`, and the message explains the cap.
- If liquidity scores `3` or less, or at least two red flags exist, the final score is capped at `4`.
- Caps are applied after the weighted total and red-flag penalties: no-stop cap first, then the
  liquidity/multiple-red-flag cap, then final clamp and rounding.
- The final score is clamped to `1..10` and rounded to one decimal.
- Verdicts are:
  - `>= 7.5`: `looks reasonable`
  - `>= 5.0 and < 7.5`: `mixed`
  - `< 5.0`: `weak / high risk`

Recognized red-flag patterns include guarantees, “sure shot”, “risk-free”, “operator”, “multibagger”, urgency language, “no loss”, and “insider”.

### H. Persistence and output

After scoring, `store.log_tip()` inserts a row into SQLite table `tips` containing:

- timestamp, source channel, and raw message;
- normalized ticker and exchange symbol;
- side and entry/target/stop;
- price at tip time;
- overall score;
- serialized scores for all eight components (including RSI and candles).

The formatted result includes the selected symbol, score, verdict, trade levels, live price, each
component's score and reasons, detected candle names with volume/trend/location context, red
flags/cap status, and the risk disclaimer. It also says candlestick patterns provide risk context,
not a prediction. `main.py` sends it to the configured Telegram output.

The new breakdown labels are `- rsi <score>: <reasons>` and
`Candles: <score>/10; <pattern> (<volume, trend, and location context>)`. The remaining six
components retain their existing `- <component> <score>: <reasons>` format.

## 5. Outcome-review pipeline

`python review.py` evaluates logged tips later; it does not affect the original score.

1. Select rows with no outcome or `open` outcome.
2. Ignore tips younger than `review.min_age_days` (default 5).
3. Fetch daily Yahoo history beginning on the tip date.
4. Mark:
   - `target` if a daily high reaches the target;
   - `stop` if a daily low reaches the stop;
   - `ambiguous` if both occur, because daily data cannot establish order;
   - `expired` after `expire_days` (default 30) if neither is hit;
   - otherwise `open`.
5. Store percentage return based on the latest close versus the price at tip.
6. Print counts, target hits, and average returns for score bands `>=7`, `5-7`, and `<5`.

This is an observational validation loop, not backtesting: it uses the calls that were actually received and has daily-bar ordering ambiguity.

## 6. Operational flow

### Live mode

```text
Telegram channel(s)
        |
        v
Telethon NewMessage handler
        |
        v
parse_tip: Ollama JSON -> validation -> regex fallback
        |
        v
equity BUY gate + aliases
        |
        v
Yahoo Finance: NSE -> BSE, history/info/calendar/news
        |
        v
FinBERT headline sentiment (GPU or CPU; neutral fallback)
        |
        v
Eight weighted rules + red flags + caps
        |
        +--> SQLite tips table
        |
        v
Formatted breakdown -> Telegram Saved Messages
```

### Manual mode

`python main.py --text "BUY RELIANCE above 2900 target 2950 SL 2870"` runs the same parsing, enrichment, scoring, and persistence path without Telegram ingestion. It prints the result to stdout.

### Review mode

`python review.py` is a separate scheduled/manual process that reads SQLite, updates outcomes using Yahoo daily data, and prints score-band performance.

## 7. Important v1 constraints

- No order placement, broker integration, portfolio management, or alerts beyond Telegram output.
- No scoring for options, futures, sells, or shorts.
- Yahoo data may be delayed, incomplete, or unavailable; missing fundamentals are generally neutral.
- LLM parsing depends on a locally running Ollama server, but regex fallback keeps basic operation available.
- Sentiment is optional and degrades to neutral.
- SQLite is a local single-file store with no migrations, concurrency strategy, or remote backup.
- Outcome review uses daily highs/lows and cannot determine intraday target-versus-stop order.
- The score must not be treated as a validated predictive signal until many logged calls show a robust separation between score bands.
- Telegram credentials, the Telethon session file, and `config.toml` are private operational secrets and should not be committed or shared.

## 8. Verification surface

The offline suite checks:

- regex extraction of a standard equity call and option detection;
- dropping LLM numbers absent from the source text;
- all daily candle patterns plus similar non-examples, flat candles, volume context, and forming-candle exclusion;
- Wilder RSI smoothing, RSI score bands, direction adjustment, and forming-candle exclusion;
- exact weight sum, eight-component message formatting, and component breakdown serialization;
- score range and caps for hype, thin liquidity, and multiple flags;
- capping the overall score at 5 when a stop-loss is missing;
- invalid stop-loss handling.

Run:

```powershell
python -m unittest discover tests
```

The report is based on the implementation in [main.py](./main.py), [tipparser.py](./tipparser.py), [market.py](./market.py), [sentiment.py](./sentiment.py), [scoring.py](./scoring.py), [store.py](./store.py), and [review.py](./review.py).


Add RSI also in the component calculator
Add candle analyser for the stock on 1 day width