# Multi-task NLP Chatbot

A lightweight scaffold for a multi-task NLP chatbot. It demonstrates how to
wire intent detection, sentiment analysis, summarization, and text
generation together, and includes a small Gradio UI for manual testing.

## Repository layout

- `app/` — Python package containing the application code and UI entry point
	- `app/main.py` — program entry (runs the Gradio UI)
	- `app/ui.py` — Gradio UI wrapper (deferred import so module is importable without Gradio)
	- `app/router.py` — routes user text + instruction to the right task
	- `app/memory.py` — small in-memory conversation store
	- `app/models/` — model implementations
		- `sentiment.py` — Hugging Face transformers sentiment pipeline (SST-2)
		- `summarizer.py` — T5-small summarization pipeline
		- `generator.py` — GPT-2 text generation pipeline
		- `intent.py` — sklearn TF-IDF + LogisticRegression intent classifier (persisted with joblib)

## Quick start

1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app UI (opens a browser window):

```bash
python -m app.main
```

## Programmatic usage

You can use the modules directly from Python (use `PYTHONPATH=.` when running
from the repo root or install the package). Example:

```python
from app.router import route_request

print(route_request("I loved this product, it was great", "sentiment"))
print(route_request("Long article text...", "summarize"))
print(route_request("Write a short poem about stars", "generate"))
```

## Notes

- The Hugging Face models (transformers) will be downloaded the first time
	you call the sentiment/summarizer/generator functions — this can take time
	and requires disk space. Use a stable internet connection when first
	running the app.
- The intent classifier is a small sklearn pipeline trained on a demo
	dataset and persisted to `app/models/intent_pipeline.joblib`. Replace the
	dataset with your labeled data for production use and retrain.
- `app/ui.py` defers importing Gradio until `launch()` so you can import the
	package without having Gradio installed.

## Testing

Run small smoke tests from the repository root:

```bash
# import and run a quick routing check
PYTHONPATH=multitask_nlp_chatbot python -c "from app.router import route_request; print(route_request('I loved it', 'sentiment'))"
```

## Troubleshooting

- If the UI fails to start because Gradio is not installed, run:

```bash
pip install -r requirements.txt
```

- If you want to avoid downloading large models locally, consider replacing
	the HF pipelines with lighter models or mocking them in tests.

## Contributing

Contributions, issues, and suggestions are welcome — open a PR with
improvements, better datasets, or more robust model handling.

