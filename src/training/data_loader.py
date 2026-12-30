
"""
TinyGPT - Batch Loader

Creates input-target batches for autoregressive
next-token prediction.
"""

from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.pt"
VAL_PATH = PROJECT_ROOT / "data" / "processed" / "val.pt"


def load_datasets():
    """Load processed training and validation tensors."""

    if not TRAIN_PATH.exists() or not VAL_PATH.exists():
        raise FileNotFoundError(
            "Processed datasets not found. "
            "Run prepare_dataset.py first."
        )

    train_data = torch.load(
        TRAIN_PATH,
        map_location="cpu",
        weights_only=True,
    )

    val_data = torch.load(
        VAL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    return train_data, val_data


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: str = "cpu",
):
    """
    Generate a batch of input-target sequences.

    x contains context tokens.
    y contains the same sequences shifted one position ahead.
    """

    if data.ndim != 1:
        raise ValueError("Dataset must be a one-dimensional tensor.")

    if data.size(0) <= block_size:
        raise ValueError("Dataset is smaller than block_size.")

    # Random starting positions for each sequence.
    starts = torch.randint(
        low=0,
        high=data.size(0) - block_size,
        size=(batch_size,),
    )

    # Build input sequences.
    x = torch.stack([
        data[i:i + block_size]
        for i in starts
    ])

    # Build target sequences shifted by one token.
    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in starts
    ])

    return x.to(device), y.to(device)
