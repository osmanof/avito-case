"""Regression checks for RoBERTa token framing; no model forward passes."""

import unittest
from pathlib import Path
from types import SimpleNamespace

from scoring.cross_encoder.dataset import build_inputs, windows


class TokenizerTests(unittest.TestCase):
    def test_removed_method_uses_original_roberta_framing(self) -> None:
        tokenizer = SimpleNamespace(bos_token_id=0, eos_token_id=2)
        self.assertEqual(build_inputs(tokenizer, [8, 9]), [0, 8, 9, 2])
        self.assertEqual(build_inputs(tokenizer, []), [0, 2])

    def test_legacy_method_is_preserved(self) -> None:
        tokenizer = SimpleNamespace(
            build_inputs_with_special_tokens=lambda ids: [0, *ids, 2]
        )
        self.assertEqual(build_inputs(tokenizer, [8]), [0, 8, 2])

    def test_real_checkpoint_tokenizer_without_model_loading(self) -> None:
        from transformers import AutoTokenizer

        path = Path(__file__).resolve().parents[1] / "models/cev/tokenizer"
        if not path.exists():
            self.skipTest("Local CEV tokenizer is not installed.")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        for text in ("", "100 руб.", "Покупатель согласен на 700 тысяч"):
            ids = tokenizer.encode(text, add_special_tokens=False)
            expected = tokenizer.encode(text, add_special_tokens=True)
            self.assertEqual(build_inputs(tokenizer, ids), expected)
        row = {"vertical": "Goods", "payload": [
            {"side": False, "text": "Цена 100 руб." * 100},
        ]}
        config = {"max_length": 64, "window_overlap": 8}
        sequences = windows(tokenizer, row, "100", config)
        self.assertGreater(len(sequences), 1)
        for sequence in sequences:
            self.assertEqual(sequence[0], tokenizer.bos_token_id)
            self.assertEqual(sequence[-1], tokenizer.eos_token_id)
            self.assertLessEqual(len(sequence), config["max_length"])


if __name__ == "__main__":
    unittest.main()
