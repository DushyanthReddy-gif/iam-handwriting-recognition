"""Unit tests for model architecture skeletons."""

import torch

from src.model import CRNNModel


def test_crnn_model_forward_shape() -> None:
    model = CRNNModel(num_classes=80)
    sample_input = torch.randn(1, 1, 32, 128)
    output = model(sample_input)
    assert output.dim() == 3
    assert output.size(0) == 1
