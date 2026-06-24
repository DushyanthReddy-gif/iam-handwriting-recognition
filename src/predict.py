"""Prediction utilities for handwritten text recognition."""

from pathlib import Path

import torch

from src.model import CRNNModel
from src.preprocess import preprocess_image


def load_model(checkpoint_path: Path, num_classes: int) -> CRNNModel:
    """Load a CRNN model from a checkpoint."""
    model = CRNNModel(num_classes=num_classes)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()
    return model


def decode_prediction(logits: torch.Tensor) -> str:
    """Decode raw model output to a transcription string."""
    # TODO: implement beam search or greedy decoding for CTC output
    return ""


def predict(image_path: str) -> str:
    """Run prediction on a single image file."""
    image = preprocess_image(Path(image_path), width=128, height=32)
    image_tensor = torch.tensor(image).unsqueeze(0).unsqueeze(0)

    checkpoint_path = Path("models/checkpoints/crnn_epoch_1.pt")
    model = load_model(checkpoint_path=checkpoint_path, num_classes=80)

    with torch.no_grad():
        logits = model(image_tensor)

    return decode_prediction(logits)
