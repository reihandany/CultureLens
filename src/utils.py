
import torch
import json

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT_DIR / "models" / "bert_best"

LABEL_PATH = (
    ROOT_DIR / "data" / "processed" / "label_mapping.json"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_bert_model():

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Model directory not found: {MODEL_DIR}"
        )

    required_files = [
        "config.json",
        "model.safetensors",
        "tokenizer.json"
    ]

    for filename in required_files:
        file_path = MODEL_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Required model file not found: {file_path}"
            )

    if not LABEL_PATH.exists():
        raise FileNotFoundError(
            f"Label mapping not found: {LABEL_PATH}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    model.to(DEVICE)
    model.eval()

    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        label_mapping = json.load(f)

    return model, tokenizer, label_mapping


def predict_social_dilemma(text, model, tokenizer, label_mapping):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=192
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )

    predicted_id = torch.argmax(
        probabilities,
        dim=1
    ).item()

    confidence = probabilities[0][predicted_id].item()

    if str(predicted_id) in label_mapping:
        predicted_label = label_mapping[str(predicted_id)]
    else:
        predicted_label = next(
            (
                label for label, idx in label_mapping.items()
                if idx == predicted_id
            ),
            str(predicted_id)
        )

    probability_list = probabilities[0].cpu().tolist()

    return predicted_label, confidence, probability_list

