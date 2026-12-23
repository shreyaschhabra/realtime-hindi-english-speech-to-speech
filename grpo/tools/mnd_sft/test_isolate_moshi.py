"""CPU check with a random tiny Moshi model: forced-silence decoding equals a training-style forward pass."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from moshi.models import LMModel

from .evaluate import generate as quality_generate
from .isolate import generate, teacher_agreement, claim, parse_variant


class Isolate(unittest.TestCase):
    def test_silent_matches_teacher_and_normal_matches_quality(self):
        for seed in range(5):
            torch.manual_seed(seed)
            lm = LMModel(delays=[0, 1, 2, 0, 1], n_q=4, dep_q=2, card=16,
                         text_card=24, dim=16, num_heads=2, num_layers=1,
                         depformer_weights_per_step=True, depformer_dim=16, depformer_num_heads=2,
                         depformer_num_layers=1, gating='silu', context=64, device='cpu', dtype=torch.float32).eval()
            ci = SimpleNamespace(lm_gen_config={})
            user = torch.randint(0, 16, (1, 2, 20))
            silence = torch.randint(0, 16, (1, 2, 20))
            self.assertEqual(generate(lm, ci, None, user, 3), quality_generate(lm, ci, None, user, 3))
            raw = generate(lm, ci, None, user, 3, silence)
            self.assertEqual(len(raw), 20)
            self.assertEqual(teacher_agreement(lm, None, user, silence, raw, 3), 1.0)

    def test_lock_and_variant(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'x.lock'
            self.assertTrue(claim(path))
            self.assertFalse(claim(path))
        self.assertEqual(parse_variant('b=normal'), ('b', 'normal', None))
        self.assertEqual(parse_variant('s=silent=/p/a.pt')[2], Path('/p/a.pt'))
        with self.assertRaises(ValueError):
            parse_variant('b=loud')


if __name__ == '__main__':
    unittest.main()
