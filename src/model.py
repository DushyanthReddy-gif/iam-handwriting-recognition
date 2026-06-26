"""Model definitions for handwritten text recognition."""

from typing import Optional

import torch
import torch.nn as nn


class CNNFeatureExtractor(nn.Module):
    """CNN backbone for feature extraction."""

    def __init__(self, in_channels: int = 1, out_channels: int = 512) -> None:
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract visual features from input images."""
        return self.conv_layers(x)


class BiLSTMBlock(nn.Module):
    """Bidirectional LSTM block for sequence modeling."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process sequential features with a BiLSTM."""
        output, _ = self.lstm(x)
        return output


class CRNNModel(nn.Module):
    """CRNN model skeleton combining CNN and BiLSTM layers."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
        cnn_out_channels: int = 512,
        lstm_hidden_size: int = 256,
    ) -> None:
        super().__init__()
        self.feature_extractor = CNNFeatureExtractor(
            in_channels=in_channels,
            out_channels=cnn_out_channels,
        )
        self.sequence_model = BiLSTMBlock(
            input_size=cnn_out_channels,
            hidden_size=lstm_hidden_size,
        )
        self.classifier = nn.Linear(lstm_hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for the CRNN model."""
        features = self.feature_extractor(x)
        batch_size, channels, height, width = features.size()

        # Flatten height dimension and treat width as sequence length
        features = features.permute(0, 3, 1, 2).contiguous()
        features = features.view(batch_size, width, channels * height)

        sequence_output = self.sequence_model(features)
        logits = self.classifier(sequence_output)
        return logits
