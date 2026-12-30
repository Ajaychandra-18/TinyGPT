
"""
TinyGPT - Dataset Preparation

1. Load the raw text corpus.
2. Load the trained BPE tokenizer.
3. Split text into training and validation sets.
4. Convert text into token IDs.
5. Save token IDs as PyTorch tensors.
"""

from pathlib import Path

import torch
from tokenizers import Tokenizer


# Resolve project directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CORPUS_PATH = PROJECT_ROOT / "data" / "raw" / "corpus.txt"
TOKENIZER_PATH = PROJECT_ROOT / "artifacts" / "tokenizer.json"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_PATH = PROCESSED_DIR / "train.pt"
VAL_PATH = PROCESSED_DIR / "val.pt"

TRAIN_SPLIT = 0.90
RANDOM_SEED = 1337


def prepare_dataset():
    """Prepare and save tokenized training and validation data."""

    # Check required input files.
    if not CORPUS_PATH.exists():
        raise FileNotFoundError(f"Corpus not found: {CORPUS_PATH}")

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_PATH}"
        )

    # Load raw text.
    text = CORPUS_PATH.read_text(encoding="utf-8")

    if len(text) < 2:
        raise ValueError("Corpus is too small.")

    # Split the raw text before tokenization.
    split_index = int(len(text) * TRAIN_SPLIT)

    train_text = text[:split_index]
    val_text = text[split_index:]

    # Load trained BPE tokenizer.
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    # Encode both splits independently.
    train_ids = tokenizer.encode(train_text).ids
    val_ids = tokenizer.encode(val_text).ids

    # Convert token IDs into PyTorch tensors.
    train_data = torch.tensor(train_ids, dtype=torch.long)
    val_data = torch.tensor(val_ids, dtype=torch.long)

    # Validate dataset sizes.
    block_size = 128

    if len(train_data) <= block_size + 1:
        raise ValueError("Training dataset is too small.")

    if len(val_data) <= block_size + 1:
        raise ValueError("Validation dataset is too small.")

    # Save processed data.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    torch.save(train_data, TRAIN_PATH)
    torch.save(val_data, VAL_PATH)

    print("\nDataset preparation completed.")
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    print(f"Training tokens: {len(train_data):,}")
    print(f"Validation tokens: {len(val_data):,}")
    print(f"Training data saved: {TRAIN_PATH}")
    print(f"Validation data saved: {VAL_PATH}")


if __name__ == "__main__":
    prepare_dataset()
