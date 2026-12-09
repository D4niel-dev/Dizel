"""Checkpoint labels: compact by default, detailed only for Dizel family."""

import pytest

from model.naming import model_display_name


@pytest.mark.parametrize(
    "filename,compact,detailed",
    [
        ("dizel-1.6-flash-preview-m1.pt", "Dizel 1.6 Flash Preview", "Dizel 1.6 Flash Preview (M1)"),
        (
            "dizel-1.6-preview-m1-sft-best.pt",
            "Dizel 1.6 Preview",
            "Dizel 1.6 Preview (SFT · M1 · Best)",
        ),
        (
            "dizel-1.6-preview-m1-final.pt",
            "Dizel 1.6 Preview",
            "Dizel 1.6 Preview (M1 · Final)",
        ),
        ("Dizel-1.5-SFT.gguf", "Dizel 1.5", "Dizel 1.5 (SFT)"),
        # Distill is already the family label, so it is not repeated.
        ("Dizel-1.5-Distill.gguf", "Dizel 1.5 Distill", "Dizel 1.5 Distill"),
        # Non-Dizel checkpoints keep their upstream naming in both modes.
        (
            "Qwen2.5-7B-Instruct.gguf",
            "Qwen2.5 7B Instruct",
            "Qwen2.5 7B Instruct",
        ),
    ],
)
def test_checkpoint_label_detail_modes(filename, compact, detailed):
    assert model_display_name(filename) == compact
    assert model_display_name(filename, detailed=True) == detailed
