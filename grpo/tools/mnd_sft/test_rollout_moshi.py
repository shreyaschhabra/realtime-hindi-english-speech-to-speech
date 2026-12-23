"""CPU checks with a random tiny Moshi model: top-1 equals greedy, replay is exact in fp32."""
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from moshi.models import LMModel
from moshi.utils.sampling import sample_token

from .capture import generate_capture
from .rollout import (rollout, teacher_logits, full_logp, behaviour_logp, bias_stats, row_seed, claim, finished)


def tiny(seed):
    torch.manual_seed(seed)
    return LMModel(delays=[0, 1, 2, 0, 1], n_q=4, dep_q=2, card=16, text_card=24, dim=16, num_heads=2,
                   num_layers=1, depformer_weights_per_step=True, depformer_dim=16, depformer_num_heads=2,
                   depformer_num_layers=1, gating='silu', context=64, device='cpu', dtype=torch.float32).eval()


class Rollout(unittest.TestCase):
    ci = SimpleNamespace(lm_gen_config={})

    def test_top1_greedy_and_exact_replay(self):
        for seed in range(5):
            lm = tiny(seed)
            user = torch.randint(0, 16, (1, 2, 20))
            kwargs = dict(temp=.8, temp_text=.7)
            raw, codes, live = rollout(lm, self.ci, None, user, 3, top_k=1, top_k_text=1, **kwargs)
            self.assertEqual(raw.tolist(), generate_capture(lm, self.ci, None, user, 3)[0])
            torch.manual_seed(100 + seed)
            raw, codes, live = rollout(lm, self.ci, None, user, 3, top_k=6, top_k_text=5, **kwargs)
            logits = teacher_logits(lm, None, user, raw, codes)
            torch.testing.assert_close(full_logp(logits, raw), live['full'], atol=1e-4, rtol=0)
            q = behaviour_logp(logits, raw, 3, 2., .7, 5)
            self.assertTrue(torch.isfinite(live['behaviour']).all())
            torch.testing.assert_close(q, live['behaviour'], atol=1e-4, rtol=0)
            stats = bias_stats(live['full'], full_logp(logits, raw), raw != 3)
            self.assertLess(stats['all']['max_abs'], 1e-4)
            torch.manual_seed(100 + seed)
            again = rollout(lm, self.ci, None, user, 3, top_k=6, top_k_text=5, **kwargs)
            self.assertTrue(torch.equal(again[0], raw) and torch.equal(again[1], codes))
            # a wrong own-audio history must be visible in the replay
            wrong = teacher_logits(lm, None, user, raw, (codes + 1) % 16)
            self.assertGreater(float((full_logp(wrong, raw) - live['full']).abs().max()), 1e-3)

    def test_behaviour_matches_library_sampler(self):
        torch.manual_seed(0)
        logits = torch.randn(1, 12)
        q = torch.stack([behaviour_logp(logits, torch.tensor([t]), 3, 2., .7, 4)[0] for t in range(12)]).exp()
        self.assertAlmostEqual(float(q.sum()), 1., places=5)
        modified = logits.clone()
        modified[:, 3] -= 2.
        counts = torch.zeros(12)
        for _ in range(20000):
            counts[int(sample_token(modified, True, .7, 4))] += 1
        self.assertLess(float((counts / 20000 - q).abs().max()), .015)

    def test_seeds_locks_and_rows(self):
        self.assertNotEqual(row_seed(1, 'a', 0), row_seed(1, 'b', 0))
        self.assertNotEqual(row_seed(1, 'a', 0), row_seed(1, 'a', 1))
        self.assertEqual(row_seed(1, 'a', 0), row_seed(1, 'a', 0))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            self.assertTrue(claim(out / 'l'))
            self.assertFalse(claim(out / 'l'))
            self.assertFalse(finished(out, 'x'))
            (out / 'rows').mkdir()
            (out / 'rows/x.json').write_text('{"codes_file": "c", "codes_sha256": "0"}')
            with self.assertRaises(ValueError):
                finished(out, 'x')
        self.assertTrue(math.isinf(float(behaviour_logp(torch.tensor([[9., 0, 0, -9]]), torch.tensor([3]), 2, 0., 1., 1)[0])))


if __name__ == '__main__':
    unittest.main()
