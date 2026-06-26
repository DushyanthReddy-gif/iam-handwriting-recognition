"""Training workflow for handwritten text recognition."""

from pathlib import Path
from typing import Any

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from src.config import BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS
from src.dataset import IAMDataset
from src.model import CRNNModel
from src.utils import initialize_logger, set_seed


logger = initialize_logger(__name__)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    """Run a single epoch of training."""
    model.train()
    epoch_loss = 0.0

    for batch in dataloader:
        # TODO: implement the full training step
        optimizer.zero_grad()
        loss = torch.tensor(0.0, device=device)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    return epoch_loss / len(dataloader) if len(dataloader) > 0 else 0.0


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Validate model performance on a hold-out set."""
    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            # TODO: implement validation logic
            loss = torch.tensor(0.0, device=device)
            val_loss += loss.item()

    return val_loss / len(dataloader) if len(dataloader) > 0 else 0.0


def save_checkpoint(model: nn.Module, checkpoint_path: Path) -> None:
    """Save model weights and state."""
    torch.save(model.state_dict(), checkpoint_path)
    logger.info(f"Saved checkpoint to {checkpoint_path}")


def train() -> None:
    """Execute the full training workflow."""
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = IAMDataset(
        image_dir=Path("data/raw"),
        labels_file=Path("data/labels/train_labels.txt"),
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    val_dataset = IAMDataset(
        image_dir=Path("data/raw"),
        labels_file=Path("data/labels/val_labels.txt"),
    )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    model = CRNNModel(num_classes=80)
    model.to(device)

    criterion = nn.CTCLoss(blank=0)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = validate(model, val_loader, criterion, device)

        logger.info(f"Epoch {epoch}/{NUM_EPOCHS} - train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

        checkpoint_path = Path("models/checkpoints") / f"crnn_epoch_{epoch}.pt"
        save_checkpoint(model, checkpoint_path)
