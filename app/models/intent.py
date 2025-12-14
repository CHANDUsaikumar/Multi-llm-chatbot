from __future__ import annotations

from pathlib import Path
from typing import List
import logging

try:
    import joblib
except Exception:  # pragma: no cover - fallback
    # Older sklearn bundled joblib in sklearn.externals (very old versions).
    try:
        from sklearn.externals import joblib  # type: ignore
    except Exception:
        raise

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


LOG = logging.getLogger(__name__)


# Path for storing the trained pipeline on disk.
MODEL_FILE = Path(__file__).resolve().parent / "intent_pipeline.joblib"


def _build_dataset() -> tuple[List[str], List[str]]:
    """Return a larger, diverse demo dataset of example phrases and labels.

    In a real project you'd replace this with a proper labelled dataset and
    possibly more preprocessing/augmentation.
    """
    texts: List[str] = [
        # sentiment
        "analyze sentiment",
        "is this positive or negative",
        "how do I feel about this",
        "I love this",
        "this makes me sad",
        "I'm so happy with the results",
        "that was terrible and awful",
        "I'm angry about this",

        # summarization
        "summarize this text",
        "shorten this paragraph",
        "give me a brief summary",
        "tl;dr",
        "write a short summary of the following article",
        "condense this document",

        # generation
        "generate a story",
        "write something for me",
        "compose a short story",
        "create a draft email",
        "please generate an example",
        "produce a creative paragraph",
    ]

    labels: List[str] = [
        "sentiment",
        "sentiment",
        "sentiment",
        "sentiment",
        "sentiment",
        "sentiment",
        "sentiment",
        "sentiment",

        "summarize",
        "summarize",
        "summarize",
        "summarize",
        "summarize",
        "summarize",

        "generate",
        "generate",
        "generate",
        "generate",
        "generate",
        "generate",
    ]

    return texts, labels


def _train_and_persist(model_path: Path) -> Pipeline:
    """Train a Tfidf + LogisticRegression pipeline, validate, and save it.

    Returns the trained sklearn Pipeline.
    """
    texts, labels = _build_dataset()

    # Create a pipeline that vectorizes text and trains a logistic regressor.
    pipeline = Pipeline(
        [
            ("vect", TfidfVectorizer(ngram_range=(1, 2), max_df=0.9)),
            ("clf", LogisticRegression(max_iter=2000)),
        ]
    )

    # Simple train/validation split to check performance before saving.
    X_train, X_val, y_train, y_val = train_test_split(texts, labels, test_size=0.2, random_state=42)
    pipeline.fit(X_train, y_train)

    val_score = pipeline.score(X_val, y_val)
    LOG.info("Intent classifier validation accuracy: %.3f", val_score)

    # Persist the entire pipeline for future imports.
    try:
        joblib.dump(pipeline, model_path)
        LOG.info("Saved intent pipeline to %s", model_path)
    except Exception as e:
        LOG.exception("Failed to save intent pipeline: %s", e)

    return pipeline


# Load or train the pipeline at import time. If a saved pipeline exists, load it
# to avoid training on every import. Otherwise train and persist the pipeline.
if MODEL_FILE.exists():
    try:
        intent_pipeline: Pipeline = joblib.load(MODEL_FILE)
        LOG.info("Loaded intent pipeline from %s", MODEL_FILE)
    except Exception:
        LOG.exception("Failed to load saved intent pipeline, retraining...")
        intent_pipeline = _train_and_persist(MODEL_FILE)
else:
    intent_pipeline = _train_and_persist(MODEL_FILE)


def detect_intent(text: str) -> str:
    """Detect a high-level intent for the given text.

    Returns one of: 'sentiment', 'summarize', 'generate'. If the input is empty
    the default 'generate' label is returned.
    """
    if not text or not text.strip():
        return "generate"

    pred = intent_pipeline.predict([text])
    return str(pred[0])


