"""Gradio demo for the trained emotion-classification models.

The demo reuses the exact preprocessing, vocabulary, and padding settings
from the training run. It does not train or alter either model.
"""

import gradio as gr
from preprocessing import clean
from text_processing import to_seq, pad_pre


EMOTION_EMOJI = {
    "sadness": "😢",
    "joy": "😄",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😮",
}

EXAMPLES = [
    "i feel so lonely and i miss my old friends",
    "i feel furious that they cancelled my flight again",
    "i feel terrified when i hear strange noises at night",
    "i feel so much love for my family",
    "i feel surprised by how generous he was",
    "i feel so happy and grateful for everything today",
]


def build_demo(paper_result, baseline_result, class_names):
    """Build and return the Gradio interface using already-trained models."""
    models = {
        "Paper BiLSTM": paper_result,
        "Baseline LSTM": baseline_result,
    }

    def predict(text, model_name):
        if not text or not text.strip():
            return {}

        result = models[model_name]
        data = result["D"]
        tokens = clean(text, remove_stop=result["cfg"].get("remove_stop", True))
        sequence = to_seq(tokens, data["word_index"])

        if not sequence:
            return {"No known words in this sentence": 1.0}

        padded = pad_pre([sequence], data["max_len"])
        probabilities = result["model"].predict(padded, verbose=0)[0]
        return {
            f"{EMOTION_EMOJI.get(label.lower(), '')} {label}": float(probability)
            for label, probability in zip(class_names, probabilities)
        }

    return gr.Interface(
        fn=predict,
        inputs=[
            gr.Textbox(lines=3, label="Enter an English sentence"),
            gr.Radio(list(models), value="Paper BiLSTM", label="Choose model"),
        ],
        outputs=gr.Label(num_top_classes=len(class_names), label="Predicted emotion"),
        examples=[[example, "Paper BiLSTM"] for example in EXAMPLES],
        title="Emotion Classification",
        description=(
            "Classify the emotion expressed in an English sentence using the "
            "trained BiLSTM or baseline LSTM model."
        ),
    )


def launch_demo(paper_result, baseline_result, class_names, share=True):
    """Launch the Gradio demo. Set share=False for a local-only link."""
    interface = build_demo(paper_result, baseline_result, class_names)
    return interface.launch(share=share)
