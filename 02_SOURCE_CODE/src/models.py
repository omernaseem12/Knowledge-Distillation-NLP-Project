"""
Student model definitions (Milestone M3+).

Main student for this project:
    google/bert_uncased_L-4_H-256_A-4

That is a small BERT:
- 4 layers (L-4)
- hidden size 256 (H-256)
- about 11M parameters (~10× smaller than bert-base)

Hard-label and KD runs must use the SAME architecture so the comparison is fair.
Optional BiLSTM can be added later; not needed for the core baseline.
"""

from __future__ import annotations

from typing import Tuple

from transformers import AutoConfig, AutoModelForSequenceClassification

# Default student from the project blueprint
DEFAULT_STUDENT_NAME = "google/bert_uncased_L-4_H-256_A-4"


def load_student_model(
    model_name: str = DEFAULT_STUDENT_NAME,
    num_labels: int = 2,
):
    """
    Load the small BERT student with a classification head for SST-2.

    The head starts with random weights; pretrained transformer weights are loaded
    from Hugging Face.
    """
    print(f"Loading student model: {model_name} (num_labels={num_labels})")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
    )
    return model


def count_parameters(model) -> Tuple[int, int]:
    """
    Count total and trainable parameters.

    Returns
    -------
    total, trainable : int, int
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def describe_student(model_name: str = DEFAULT_STUDENT_NAME) -> None:
    """Print a short architecture summary (useful for the report)."""
    config = AutoConfig.from_pretrained(model_name)
    print("Student config summary:")
    print(f"  model_type:     {config.model_type}")
    print(f"  num_hidden_layers: {getattr(config, 'num_hidden_layers', '?')}")
    print(f"  hidden_size:    {getattr(config, 'hidden_size', '?')}")
    print(f"  num_attention_heads: {getattr(config, 'num_attention_heads', '?')}")
    print(f"  vocab_size:     {getattr(config, 'vocab_size', '?')}")
