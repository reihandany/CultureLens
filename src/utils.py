
import torch
import json

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# Root project directory
ROOT_DIR = Path(__file__).resolve().parent.parent

# Model and label paths
MODEL_DIR = ROOT_DIR / "models" / "bert_best"

LABEL_PATH = (
    ROOT_DIR / "data" / "processed" / "label_mapping.json"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_bert_model():

    # Check model directory
    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Model directory not found: {MODEL_DIR}"
        )

    # Check required files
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

    # Check label mapping
    if not LABEL_PATH.exists():
        raise FileNotFoundError(
            f"Label mapping not found: {LABEL_PATH}"
        )

    # Load tokenizer locally
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    # Load BERT locally
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    model.to(DEVICE)
    model.eval()

    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        label_mapping = json.load(f)

    return model, tokenizer, label_mapping
