from typing import Any

from app.models.intent import detect_intent
from app.models.sentiment import analyze_sentiment
from app.models.summarizer import summarize_text
from app.models.generator import generate_text


def route_request(user_text: str, instruction: str) -> str:
    """Route a user request to the appropriate NLP task.

    The function uses intent detection on the provided `instruction` text to
    determine which sub-module to call. If `instruction` is empty or set to
    'auto', the intent is detected from `user_text` instead.

    Returns a human-readable string result for the chosen task. Handles
    unknown intents gracefully.
    """
    if not instruction or instruction.strip().lower() == "auto":
        intent = detect_intent(user_text)
    else:
        intent = detect_intent(instruction)

    intent = (intent or "").lower()

    if intent == "sentiment":
        result: Any = analyze_sentiment(user_text)
        # result expected to be a dict with 'label' and 'score'
        label = result.get("label", "UNKNOWN")
        score = result.get("score", None)
        if isinstance(score, float):
            return f"Sentiment: {label} ({score:.2f})"
        return f"Sentiment: {label}"

    if intent == "summarize":
        return summarize_text(user_text)

    if intent == "generate":
        return generate_text(user_text)

    # Unknown intent
    return "Sorry, I couldn't understand the requested task. Try 'summarize', 'sentiment' or 'generate'."
