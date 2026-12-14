"""FinBERT headline sentiment on the GPU (falls back to CPU, or returns None if transformers/torch are missing)."""
import logging

log = logging.getLogger("tipscore.sentiment")
_pipe = None


def _load():
    global _pipe
    if _pipe is None:
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        log.info("Loading FinBERT on %s", "GPU" if device == 0 else "CPU")
        _pipe = pipeline("text-classification", model="ProsusAI/finbert", top_k=None, device=device)
    return _pipe


def headline_sentiment(headlines):
    """Mean of (positive - negative) over recent headlines, in [-1, 1]. None if unavailable."""
    if not headlines:
        return None
    try:
        pipe = _load()
        out = pipe(headlines[:10], truncation=True)
    except Exception as e:
        log.warning("Sentiment unavailable: %s", e)
        return None
    vals = []
    for r in out:
        d = {x["label"].lower(): x["score"] for x in r}
        vals.append(d.get("positive", 0.0) - d.get("negative", 0.0))
    return sum(vals) / len(vals) if vals else None
