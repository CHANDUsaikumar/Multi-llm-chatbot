from typing import Optional

from transformers import pipeline

# Load the summarization pipeline once at import time. We use T5-small
# which is compact and suitable for demos. For better quality use a larger
# model (e.g., facebook/bart-large-cnn or t5-base).
_summarizer = pipeline("summarization", model="t5-small")


def summarize_text(text: str, *, max_length: int = 150, min_length: int = 30) -> str:
    """Summarize the provided `text` using a T5 summarization pipeline.

    The pipeline is loaded once at import time for efficiency. Returns the
    generated summary text (string). Reasonable defaults for `max_length`
    and `min_length` are provided; tune them for your data.

    Args:
        text: The input document to summarize.
        max_length: Maximum number of tokens in the generated summary.
        min_length: Minimum number of tokens in the generated summary.

    Returns:
        A single string containing the summary. Returns an empty string for
        empty or whitespace-only input.
    """
    if not text or not text.strip():
        return ""

    # Some T5-based summarizers perform better when prefixed (e.g. "summarize: ").
    # The HF pipeline will handle many models, so this is optional but harmless.
    input_text = text.strip()
    if not input_text.lower().startswith("summarize:"):
        input_text = "summarize: " + input_text

    # Request the pipeline to truncate long inputs and produce a concise summary.
    result = _summarizer(input_text, max_length=max_length, min_length=min_length, truncation=True)
    if not result:
        return ""
    return str(result[0].get("summary_text", ""))
