"""RQO loss, length-normalized log-prob, EMA Z normalizer, and mini-model training checks.
Skipped unless torch and transformers are installed.
"""
import importlib.util
import unittest

HAVE = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))


@unittest.skipUnless(HAVE, "needs torch and transformers")
class TestRQOTorch(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel
        torch.manual_seed(0)
        self.torch = torch
        self.model = GPT2LMHeadModel(GPT2Config(vocab_size=50, n_positions=64, n_embd=32, n_layer=1, n_head=2))

    def test_logprob_ignores_prompt_tokens(self):
        from crd.train.rqo_trainer import sequence_logprob
        t = self.torch
        self.model.eval()
        ids = t.tensor([[1, 2, 3, 4, 5]])
        attn = t.ones_like(ids)
        full_sum = sequence_logprob(self.model, ids, attn, t.tensor([[0, 1, 1, 1, 1]]), mode="sum")
        part_sum = sequence_logprob(self.model, ids, attn, t.tensor([[0, 0, 0, 1, 1]]), mode="sum")
        self.assertLess(full_sum.item(), part_sum.item())  # more tokens -> lower (more negative) sum
        # Default mode is "mean" (length-normalized sequence log-likelihood per Rebuttal W4)
        mean = sequence_logprob(self.model, ids, attn, t.tensor([[0, 0, 0, 1, 1]]))
        self.assertAlmostEqual(mean.item(), part_sum.item() / 2, places=5)

    def test_rqo_step_increases_margin(self):
        from crd.rqo import EMAZNormalizer
        from crd.train.rqo_trainer import rqo_loss, sequence_logprob
        t = self.torch
        win = t.tensor([[1, 2, 7, 8, 9]])
        lose = t.tensor([[1, 2, 30, 31, 32]])
        attn = t.ones_like(win)
        msk = t.tensor([[0, 0, 1, 1, 1]])
        opt = t.optim.AdamW(self.model.parameters(), lr=1e-2)
        norm = EMAZNormalizer(beta=0.1, ema_decay=0.99, eps_clip=0.2)

        def margin():
            with t.no_grad():
                return (sequence_logprob(self.model, win, attn, msk) - sequence_logprob(self.model, lose, attn, msk)).item()

        before = margin()
        for _ in range(20):
            w = t.tensor(norm.compute_weights([1.5]))
            loss, _ = rqo_loss(sequence_logprob(self.model, win, attn, msk),
                               sequence_logprob(self.model, lose, attn, msk), w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertGreater(margin(), before)

    def test_weight_scales_loss(self):
        from crd.train.rqo_trainer import rqo_loss
        t = self.torch
        lw, ll = t.tensor([-10.0]), t.tensor([-9.0])
        l1, _ = rqo_loss(lw, ll, t.tensor([1.0]))
        l2, _ = rqo_loss(lw, ll, t.tensor([2.0]))
        self.assertAlmostEqual(l2.item(), 2 * l1.item(), places=6)


if __name__ == "__main__":
    unittest.main()
