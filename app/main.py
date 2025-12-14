"""Entry point for the multitask_nlp_chatbot application.

Imports and launches the Gradio UI when executed directly.
"""

from app.ui import launch


def main() -> None:
    """Start the Gradio-based UI."""
    launch()


if __name__ == "__main__":
    main()
