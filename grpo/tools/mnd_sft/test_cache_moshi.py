"""CPU check with a random tiny Moshi: cached audio equals what a training-style row expects."""
import unittest
from types import SimpleNamespace

import torch
from moshi.models import LMModel

from .cache_own_audio import own_audio, forced_text, row_frames
from .capture import generate_capture
from .core import temporal_inputs


class Cache(unittest.TestCase):
    def test_forced_and_free(self):
        ci = SimpleNamespace(lm_gen_config={})
        for seed in range(5):
            torch.manual_seed(seed)
            lm = LMModel(delays=[0, 1, 2, 0, 1], n_q=4, dep_q=2, card=16, text_card=24, dim=16, num_heads=2,
                         num_layers=1, depformer_weights_per_step=True, depformer_dim=16, depformer_num_heads=2,
                         depformer_num_layers=1, gating='silu', context=64, device='cpu', dtype=torch.float32).eval()
            user = torch.randint(0, 16, (1, 2, 20))
            free = own_audio(lm, ci, None, user, 3)
            self.assertEqual(free[0, 0].tolist(), generate_capture(lm, ci, None, user, 3)[0])
            forced = forced_text([3, 7, 8, 3, 9, 2], 0, 20, 3)
            cached = own_audio(lm, ci, None, user, 3, forced)
            self.assertEqual(cached.shape, (1, 3, 20))
            self.assertTrue(torch.equal(cached[0, 0], forced))
            # A training-style forward over the cached row must pick exactly the cached audio codes at every
            # step: this fails if the codes sit on the wrong clock or were made for other text. The row is
            # already on the generator's (delayed) clock, so the depformer is fed directly, not through
            # LMModel.forward, which would apply the delays a second time.
            def picks(row):
                inputs = temporal_inputs(lm._get_initial_token(), lm.delays, row, user)
                hidden, _ = lm.forward_text(inputs, None, None)
                full = torch.cat([row, torch.zeros_like(user)], 1)
                return lm.forward_depformer_training(full, hidden).argmax(-1)
            for row in (free, cached):
                self.assertTrue(torch.equal(picks(row), row[:, 1:]))
            shifted = cached.clone()
            shifted[:, 1:] = torch.roll(cached[:, 1:], 1, -1)
            self.assertFalse(torch.equal(picks(shifted), shifted[:, 1:]))
            self.assertEqual(row_frames(1.0, 5, 0, 2), 138)
            self.assertEqual(row_frames(1.0, 500, 0, 2), 503)


if __name__ == '__main__':
    unittest.main()
