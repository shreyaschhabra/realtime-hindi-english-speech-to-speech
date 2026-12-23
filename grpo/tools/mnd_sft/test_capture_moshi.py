"""CPU integration against installed Moshi with a random tiny model; no checkpoint, no CUDA."""
import unittest
from types import SimpleNamespace

import torch
from torch.nn.utils import parametrize
from moshi.models import LMModel

from .adapters import attach
from .capture import generate_capture, output_frames
from .evaluate import generate


class CaptureTest(unittest.TestCase):
    def test_matches_quality_generator_and_zero_adapter(self):
        torch.manual_seed(1773)
        lm = LMModel(delays=[0, 1, 2, 0, 1], n_q=4, dep_q=2, card=16,
                     text_card=24, dim=16, num_heads=2, num_layers=1,
                     depformer_weights_per_step=True, depformer_dim=16, depformer_num_heads=2,
                     depformer_num_layers=1, gating='silu', context=64, device='cpu', dtype=torch.float32).eval()
        ci = SimpleNamespace(lm_gen_config={})
        user = torch.randint(0, 16, (1, 2, 14))
        raw, frames = generate_capture(lm, ci, None, user, 3)
        self.assertEqual(raw, generate(lm, ci, None, user, 3))
        self.assertEqual(frames.shape[:2], (1, 3))
        # the returned text channel is the raw token stream shifted by one fixed offset
        text = frames[0, 0].tolist()
        warm_steps = user.shape[-1] - len(text)
        self.assertGreater(warm_steps, 0)
        offsets = [k for k in range(len(raw) - len(text) + 1) if raw[k:k + len(text)] == text]
        print('raw_tokens', len(raw), 'output_frames', len(text), 'offsets', offsets)
        self.assertTrue(offsets)
        output_frames(frames, 3, 2)
        names = attach(lm, 2, 2)
        raw_zero, frames_zero = generate_capture(lm, ci, None, user, 3)
        self.assertEqual(raw, raw_zero)
        self.assertTrue(torch.equal(frames, frames_zero))
        modules = dict(lm.transformer.named_modules())
        for name in names:
            parametrize.remove_parametrizations(modules[name], 'weight', leave_parametrized=False)
        self.assertFalse(any(parametrize.is_parametrized(m) for m in lm.modules()))
        self.assertEqual(generate_capture(lm, ci, None, user, 3)[0], raw)


if __name__ == '__main__':
    unittest.main()
