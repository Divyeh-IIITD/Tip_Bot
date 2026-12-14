"""Listens to Telegram channels, scores each equity BUY tip 1-10, sends the result to your Saved Messages.

Run:    python main.py
Test:   python main.py --text "BUY RELIANCE above 2900 target 2950 SL 2870"   (no Telegram needed)
"""
import argparse
import os
import asyncio
import logging
import tomllib

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import store
from market import DEFAULT_ALIASES, fetch_market, suggest_symbols
from scoring import format_message, score_tip
from sentiment import headline_sentiment
from tipparser import parse_tip

log = logging.getLogger("tipscore")
FOOTER = "A summary of risk factors, not a prediction or advice."


def load_config():
    with open("config.toml", "rb") as f:
        return tomllib.load(f)


def process(text, channel, cfg):
    """Blocking pipeline: parse -> market data -> sentiment -> score -> log. Returns message or None."""
    tip = parse_tip(text, cfg)
    if not tip:
        return None
    if tip["instrument"] != "equity" or tip["side"] != "BUY":
        log.info("Skipping %s %s %s (v1 scores equity BUY calls only)", tip["instrument"], tip["side"], tip["ticker"])
        return None
    aliases = {**DEFAULT_ALIASES, **{k.upper(): v for k, v in cfg.get("aliases", {}).items()}}
    tip["ticker"] = aliases.get(tip["ticker"], tip["ticker"])
    data = fetch_market(tip["ticker"])
    if data is None:
        hint = suggest_symbols(tip["ticker"])
        msg = f"Could not find {tip['ticker']} on NSE/BSE (Yahoo). Check the symbol manually."
        if hint:
            msg += "\nPossible matches: " + ", ".join(hint)
            msg += "\nIf one is right, add it under [aliases] in config.toml."
        return msg
    res = score_tip(tip, data, headline_sentiment(data["headlines"]), text)
    store.log_tip(channel, text, tip, data["symbol"], res)
    return format_message(tip, res, data["symbol"])


async def run_bot(cfg):
    from telethon import TelegramClient, events

    tg = cfg["telegram"]
    client = TelegramClient("tipscore_session", tg["api_id"], tg["api_hash"])

    # ignore blank entries such as "" left over in config.toml
    sources = [c.strip() if isinstance(c, str) else c for c in tg.get("channels", [])]
    sources = [c for c in sources if c not in ("", None)]
    if tg.get("read_saved_messages", False):
        sources.append("me")  # forward or paste tips into your Saved Messages
    output = tg.get("output", "me")  # where results are sent; "me" = Saved Messages

    @client.on(events.NewMessage(chats=sources))
    async def handler(event):
        text = event.raw_text or ""
        if FOOTER in text:  # one of the bot's own results: never score it (prevents a loop)
            return
        chat = await event.get_chat()
        if getattr(chat, "is_self", False):
            name = "Saved Messages"
        else:
            name = getattr(chat, "title", None) or getattr(chat, "username", "") or "channel"
        msg = await asyncio.to_thread(process, text, name, cfg)
        if msg:
            await client.send_message(output, f"[{name}]\n{msg}")

    await client.start()  # first run asks for your phone number and the login code
    log.info("Listening on %s", sources)
    await client.run_until_disconnected()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "huggingface_hub", "urllib3", "peewee"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # hides "symbol not found" noise
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", help="score one message from the command line and exit")
    args = ap.parse_args()
    cfg = load_config()
    if args.text:
        print(process(args.text, "manual", cfg) or "Not a scorable equity BUY tip.")
    else:
        asyncio.run(run_bot(cfg))