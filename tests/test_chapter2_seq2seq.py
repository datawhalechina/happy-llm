"""Offline checks for the Chapter 2 encoder-decoder example."""

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "chapter2" / "code"))
from transformer import ModelArgs, Transformer


class Seq2SeqTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(109)
        args = ModelArgs(n_embd=8, n_heads=3, dim=12, dropout=0.0, max_seq_len=6,
                         vocab_size=16, block_size=8, n_layer=1, bos_token_id=2)
        self.model = Transformer(args)
        self.src = torch.tensor([[3, 4, 5, 6, 1], [7, 8, 9, 10, 1]])
        self.tgt = torch.tensor([[2, 11, 12, 1], [2, 13, 14, 1]])

    def test_cross_attention_matches_torch(self):
        attn = self.model.transformer.decoder.layers[0].attention
        q = torch.randn(2, 3, 8)
        kv = torch.randn(2, 5, 8)

        def heads(x):
            return x.reshape(2, -1, attn.n_heads, attn.head_dim).transpose(1, 2)

        output = F.scaled_dot_product_attention(
            heads(attn.wq(q)), heads(attn.wk(kv)), heads(attn.wv(kv))
        )
        expected = attn.wo(output.transpose(1, 2).reshape(2, 3, -1))
        torch.testing.assert_close(attn(q, kv, kv), expected)

    def test_unequal_lengths_and_backward(self):
        labels = self.tgt[:, 1:]
        for src_len in (2, 5):
            with self.subTest(src_len=src_len):
                self.model.zero_grad()
                logits, loss = self.model(self.src[:, :src_len], labels,
                                          decoder_input_ids=self.tgt[:, :-1])
                self.assertEqual(logits.shape, (2, 3, 16))
                torch.testing.assert_close(loss, F.cross_entropy(logits.transpose(1, 2), labels))
                loss.backward()
                for param in self.model.parameters():
                    self.assertTrue(torch.isfinite(param.grad).all())
                # Token 3 is only present on the source side.
                self.assertGreater(self.model.transformer.wte.weight.grad[3].abs().sum().item(), 0)

    def test_two_positional_arguments_still_train_with_shifted_labels(self):
        labels = self.tgt[:, 1:]
        logits, loss = self.model(self.src, labels)
        self.assertIsNotNone(loss)
        expected = self.model(self.src, labels, decoder_input_ids=self.tgt[:, :-1])
        torch.testing.assert_close((logits, loss), expected)

    def test_predictions_cannot_see_current_or_future_labels(self):
        labels = self.tgt[:, 1:]
        changed = labels.clone()
        changed[:, 1] = 15
        logits, _ = self.model(self.src, labels)
        other, _ = self.model(self.src, changed)
        torch.testing.assert_close(logits[:, :2], other[:, :2])
        self.assertFalse(torch.allclose(logits[:, 2], other[:, 2]))

    def test_inference_uses_bos_or_explicit_prefix(self):
        self.model.eval()
        logits, _ = self.model(self.src, self.tgt[:, 1:])
        first, loss = self.model(self.src)
        self.assertIsNone(loss)
        torch.testing.assert_close(first, logits[:, :1])
        next_token, loss = self.model(self.src, decoder_input_ids=self.tgt[:, :2])
        self.assertIsNone(loss)
        torch.testing.assert_close(next_token, logits[:, 1:2])

    def test_ignore_index_does_not_reach_embedding(self):
        labels = torch.tensor([[11, -1, 1], [13, 14, 1]])
        logits, loss = self.model(self.src, labels)
        expected = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-1)
        torch.testing.assert_close(loss, expected)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.model(self.src, self.tgt[:, 1:], decoder_input_ids=self.tgt)
        with self.assertRaises(ValueError):
            self.model(self.src, decoder_input_ids=self.tgt[:1])
        with self.assertRaises(ValueError):
            self.model(self.src, decoder_input_ids=torch.ones(2, 7, dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
