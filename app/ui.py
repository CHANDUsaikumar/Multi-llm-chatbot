from app.router import route_request
from app.models.intent import detect_intent


def chatbot_ui(text: str, instruction: str):
    """Return detected intent and the task result as a tuple.

    The route_request function performs the requested task and returns a
    human-readable string result. We also display the detected intent.
    """
    if not instruction or instruction.strip().lower() == "auto":
        detected = detect_intent(text)
        result = route_request(text, "auto")
    else:
        detected = detect_intent(instruction)
        result = route_request(text, instruction)

    return detected, result


def launch():
    """Construct and launch the Gradio interface. If Gradio is not
    installed, print instructions instead of raising an ImportError.
    """
    try:
        import gradio as gr
    except Exception:
        print("Gradio not installed. Install with: pip install -r requirements.txt")
        print("You can still use app.router.route_request() programmatically.")
        return

    iface = gr.Interface(
        fn=chatbot_ui,
        inputs=[gr.Textbox(label="User Input"), gr.Textbox(label="Instruction (or 'auto')")],
        outputs=[gr.Textbox(label="Detected Intent"), gr.Textbox(label="Result")],
        title="Multi-Task NLP Chatbot",
    )

    iface.launch()
