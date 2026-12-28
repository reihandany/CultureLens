import torch
import json

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT_DIR / "models" / "bert_best"

LABEL_PATH = (
    ROOT_DIR / "data" / "processed" / "label_mapping.json"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_bert_model():

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR)
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR)
    )

    model.to(DEVICE)
    model.eval()

    with open(LABEL_PATH, encoding="utf-8") as f:
        label_mapping = json.load(f)

    return model, tokenizer, label_mapping


def predict_social_dilemma(
    text,
    model,
    tokenizer,
    label_mapping
):

    inputs = tokenizer(
        text,
        max_length=192,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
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

    predicted_id = probabilities.argmax(dim=1).item()

    predicted_label = label_mapping[str(predicted_id)]

    confidence = probabilities[0, predicted_id].item()

    return predicted_label, confidence, probabilities[0].cpu().tolist()