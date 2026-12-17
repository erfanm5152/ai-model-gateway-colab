"""Create the deterministic, random-weight BERT fixture used by the CPU check."""

import argparse
from pathlib import Path

SEED = 2718
DIMENSIONS = 24


def create_fixture(destination: Path) -> None:
    import torch
    from tokenizers import BertWordPieceTokenizer
    from transformers import BertConfig, BertModel

    destination.mkdir(exist_ok=True, parents=True)
    vocabulary = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
        "a", "gateway", "routes", "model", "requests", ".",
        "paris", "is", "city",
    ]
    words = destination / "vocab.txt"
    words.write_text("\n".join(vocabulary) + "\n", encoding="utf-8")
    tokenizer = BertWordPieceTokenizer(str(words), lowercase=True)
    tokenizer.save(str(destination / "tokenizer.json"))
    (destination / "tokenizer_config.json").write_text(
        '{"tokenizer_class":"BertTokenizer","do_lower_case":true,"model_max_length":64}\n',
        encoding="utf-8",
    )
    torch.manual_seed(SEED)
    BertModel(BertConfig(
        vocab_size=len(vocabulary), hidden_size=DIMENSIONS, num_attention_heads=2,
        num_hidden_layers=1, intermediate_size=32, max_position_embeddings=64,
    )).save_pretrained(destination, safe_serialization=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Output directory for the fixture")
    create_fixture(parser.parse_args().directory)
