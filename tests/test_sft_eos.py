import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoTokenizer


CODE = Path(__file__).resolve().parents[1] / "docs" / "chapter5" / "code"
sys.path.insert(0, str(CODE))

from dataset import PretrainDataset, SFTDataset
from k_model import ModelConfig, Transformer


class SharedPadEosTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(CODE / "tokenizer_k", local_files_only=True)
        config = ModelConfig(dim=16, n_layers=1, n_heads=2, n_kv_heads=1,
                             multiple_of=8, max_seq_len=64, vocab_size=len(cls.tokenizer))
        config.pad_token_id = cls.tokenizer.pad_token_id
        cls.model = Transformer(config).eval()

    def sample(self, data, dataset=SFTDataset, length=64):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.jsonl"
            path.write_text(json.dumps(data) + "\n", encoding="utf-8")
            return dataset(path, self.tokenizer, max_length=length)[0]

    def test_only_assistant_endings_contribute_to_loss(self):
        eos = self.tokenizer.eos_token_id
        self.assertEqual(eos, self.tokenizer.pad_token_id)
        x, y, mask = self.sample([
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Bye"},
            {"role": "assistant", "content": "Goodbye"},
        ])
        # The first four EOS positions end messages. The remaining ones are padding.
        ends = (x[1:] == eos).nonzero().flatten()
        self.assertGreater(ends.numel(), 4)
        self.assertEqual(y[ends[:4]].tolist(), [-100, eos, -100, eos])
        self.assertTrue((y[ends[4:]] == -100).all())
        self.assertTrue(torch.equal(y != -100, mask.bool()))
        self.assertTrue((x >= 0).all())

        out = self.model(x[None], y[None])
        self.assertTrue((out.last_loss[mask == 0] == 0).all())
        eos_loss = out.last_loss[y == eos]
        self.assertEqual(eos_loss.numel(), 2)
        self.assertTrue((eos_loss > 0).all())
        grad, = torch.autograd.grad(eos_loss.sum(), out.logits)
        self.assertTrue((grad[0, y == eos, eos] < 0).all())

    def test_no_complete_reply(self):
        x, y, mask = self.sample([{"role": "user", "content": "Hi"}])
        self.assertFalse(mask.any())
        self.assertTrue((y == -100).all())
        self.assertTrue((self.model(x[None], y[None]).last_loss == 0).all())

    def test_reply_ending_at_sequence_limit(self):
        messages = [{"role": "assistant", "content": "Hello"}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False)
        end = self.tokenizer(text)["input_ids"].index(self.tokenizer.eos_token_id)
        x, y, mask = self.sample(messages, length=end + 1)
        self.assertEqual(y[-1], self.tokenizer.eos_token_id)
        self.assertEqual(mask[-1], 1)
        self.assertGreater(self.model(x[None], y[None]).last_loss[-1], 0)
        _, truncated, mask = self.sample(messages, length=end)
        self.assertFalse(mask.any())
        self.assertTrue((truncated == -100).all())

    def test_pretraining_keeps_shifted_token_ids(self):
        x, y, mask = self.sample({"text": "Hello"}, PretrainDataset)
        self.assertTrue(torch.equal(x[1:], y[:-1]))
        self.assertTrue((y[mask == 0] == self.tokenizer.pad_token_id).all())
        loss = self.model(x[None], y[None]).last_loss
        self.assertTrue((loss[mask == 0] == 0).all())
        self.assertTrue((loss[mask == 1] > 0).all())
