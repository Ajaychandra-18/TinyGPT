
"""
TinyGPT - Byte-Level BPE Tokenizer

Trains a subword tokenizer using the project's text corpus
and saves the trained tokenizer for later model training
and inference.
"""

from pathlib import Path

from tokenizers import Tokenizer, decoders, models
from tokenizers import pre_tokenizers, trainers


# Resolve project root independently of the terminal location.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset and tokenizer output locations.
CORPUS_PATH = PROJECT_ROOT / "data" / "raw" / "corpus.txt"
OUTPUT_PATH = PROJECT_ROOT / "artifacts" / "tokenizer.json"

# Special tokens used by our language model.
SPECIAL_TOKENS = [
    "[UNK]",
    "[PAD]",
    "[BOS]",
    "[EOS]",
]


def train_tokenizer(
    corpus_path: Path,
    output_path: Path,
    vocab_size: int = 8000,
    min_frequency: int = 2,
) -> Tokenizer:
    """
    Train and save a Byte-Level BPE tokenizer.

    Args:
        corpus_path: Location of the training text.
        output_path: Location to save tokenizer.json.
        vocab_size: Maximum vocabulary size.
        min_frequency: Minimum frequency for BPE merges.

    Returns:
        The trained tokenizer.
    """

    # Validate the training corpus.
    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Training corpus not found: {corpus_path}"
        )

    if corpus_path.stat().st_size == 0:
        raise ValueError("Training corpus is empty.")

    if vocab_size <= len(SPECIAL_TOKENS):
        raise ValueError("Vocabulary size is too small.")

    # Initialize the BPE model.
    tokenizer = Tokenizer(
        models.BPE(unk_token="[UNK]")
    )

    # Byte-level pre-tokenization handles arbitrary text
    # and provides coverage of all byte values.
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )

    # Convert byte-level tokens back into readable text.
    tokenizer.decoder = decoders.ByteLevel()

    # Configure the BPE vocabulary trainer.
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    # Learn subword merges from the corpus.
    tokenizer.train(
        files=[str(corpus_path)],
        trainer=trainer,
    )

    # Create output directory if necessary.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save tokenizer configuration and vocabulary.
    tokenizer.save(str(output_path))

    print("\nTokenizer training completed.")
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    print(f"Saved tokenizer: {output_path}")

    return tokenizer


def main() -> None:
    """Train and verify the tokenizer."""

    tokenizer = train_tokenizer(
        corpus_path=CORPUS_PATH,
        output_path=OUTPUT_PATH,
        vocab_size=8000,
        min_frequency=2,
    )

    # Verify encoding and decoding.
    sample_text = "TinyGPT is building a language model."

    encoded = tokenizer.encode(sample_text)
    decoded = tokenizer.decode(encoded.ids)

    print("\n--- Tokenizer verification ---")
    print("Original text:", sample_text)
    print("Token IDs:", encoded.ids)
    print("Tokens:", encoded.tokens)
    print("Decoded text:", decoded)

    assert decoded == sample_text, "Encode/decode verification failed!"

    print("\nEncode/decode verification passed!")


if __name__ == "__main__":
    main()
