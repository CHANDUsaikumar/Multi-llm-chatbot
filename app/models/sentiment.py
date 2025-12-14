from typing import Dict

from transformers import pipeline

# Load the sentiment analysis pipeline once at import time for efficiency.
# Uses a small fine-tuned DistilBERT model for SST-2 sentiment classification.
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
)


def analyze_sentiment(text: str) -> Dict[str, float]:
    """Analyze sentiment for `text` using a Hugging Face pipeline.

    The model is loaded once at import time. The function returns a simple
    dictionary with two keys:

    - "label": str, e.g. "POSITIVE" or "NEGATIVE"
    - "score": float, confidence score in [0.0, 1.0]

    Empty or whitespace-only input returns a neutral score of 0.0.
    """
    if not text or not text.strip():
        return {"label": "NEUTRAL", "score": 0.0}

    # pipeline returns a list of dicts, take the first result
    result = sentiment_pipeline(text, truncation=True)
    r = result[0] if result else {"label": "NEUTRAL", "score": 0.0}

    return {"label": str(r.get("label")), "score": float(r.get("score", 0.0))}
