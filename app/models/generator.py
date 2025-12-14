from typing import Dict

from transformers import pipeline

# Load the GPT-2 text-generation pipeline once at import time. This keeps
# repeated imports fast; replace with a different model for higher quality.
_generator = pipeline("text-generation", model="gpt2")


def generate_text(prompt: str, *, max_new_tokens: int = 100, temperature: float = 0.8) -> str:
    """Generate a continuation for `prompt` using GPT-2.

    The text-generation pipeline is created at import time. Generation uses
    sampling (not greedy) with sensible defaults for diversity. The function
    returns the generated text (prompt + continuation) as a single string.

    Args:
        prompt: Input prompt to continue.
        max_new_tokens: Maximum number of new tokens to generate.
        temperature: Sampling temperature (higher -> more random).

    Returns:
        A string containing the prompt followed by the generated continuation.
        For empty input, returns an empty string.
    """
    if not prompt or not prompt.strip():
        return ""

    # Use sampling with a limited number of new tokens for safety.
    out = _generator(
        prompt,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
    )

    if not out:
        return ""

    # HF pipelines typically return a dict with 'generated_text'.
    return str(out[0].get("generated_text", ""))
