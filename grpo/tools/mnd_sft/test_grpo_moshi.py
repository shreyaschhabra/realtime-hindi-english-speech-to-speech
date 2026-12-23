"""CPU checks of the GRPO pilot with a random tiny Moshi model and fake reward inputs."""
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from moshi.models import LMModel

from .adapters import attach
from .capture import generate_capture
from .grpo_train import (sample_group, text_logits, sampling_logq, support_of, adapter_off,
                         words_and_times, counted, group_advantages)
from . import reward_v1 as R


def tiny(seed):
    torch.manual_seed(seed)
    return LMModel(delays=[0, 1, 2, 0, 1], n_q=4, dep_q=2, card=16, text_card=24, dim=16, num_heads=2,
                   num_layers=1, depformer_weights_per_step=True, depformer_dim=16, depformer_num_heads=2,
                   depformer_num_layers=1, gating='silu', context=64, device='cpu', dtype=torch.float32).eval()


class Grpo(unittest.TestCase):
    ci = SimpleNamespace(lm_gen_config={})

    def test_batched_rollout_greedy_and_teacher(self):
        for seed in range(4):
            lm = tiny(seed)
            user = torch.randint(0, 16, (1, 2, 20))
            greedy = generate_capture(lm, self.ci, None, user, 3)[0]
            tokens, codes = sample_group(lm, self.ci, None, user, 3, 3, temp=1., temp_text=1., top_k=1,
                                         top_k_text=1, greedy=True)
            for g in range(3):
                self.assertEqual(tokens[g].tolist(), greedy)
            torch.manual_seed(50 + seed)
            tokens, codes = sample_group(lm, self.ci, None, user, 3, 4, temp=.8, temp_text=.7, top_k=6, top_k_text=5)
            self.assertEqual(tuple(tokens.shape), (4, 20))
            self.assertEqual(tuple(codes.shape), (4, 2, 20))
            self.assertGreater(len({tuple(t.tolist()) for t in tokens}), 1)
            for g in range(4):
                logits = text_logits(lm, None, user, tokens[g], codes[g])
                support = support_of(logits, 3, 2., 5)
                q = sampling_logq(logits, tokens[g], 3, 2., .7, support)
                self.assertTrue(torch.isfinite(q).all(), 'a sampled token fell outside the teacher support')

    def test_adapter_starts_at_base_and_one_step_moves_it(self):
        lm = tiny(7)
        user = torch.randint(0, 16, (1, 2, 20))
        torch.manual_seed(3)
        tokens, codes = sample_group(lm, self.ci, None, user, 3, 4, temp=.8, temp_text=.7, top_k=6, top_k_text=5)
        before = [text_logits(lm, None, user, tokens[g], codes[g]).detach() for g in range(4)]
        attach(lm, 2, 2)
        for g in range(4):
            torch.testing.assert_close(text_logits(lm, None, user, tokens[g], codes[g]), before[g])
        params = [p for p in lm.parameters() if p.requires_grad]
        opt = torch.optim.SGD(params, lr=.05)
        support = support_of(before[0], 3, 2., 5)
        old = float(sampling_logq(before[0], tokens[0], 3, 2., .7, support).sum())
        for _ in range(5):  # positive advantage on one attempt: its probability must rise
            opt.zero_grad()
            logits = text_logits(lm, None, user, tokens[0], codes[0])
            (-sampling_logq(logits, tokens[0], 3, 2., .7, support).sum()).backward()
            opt.step()
        after = text_logits(lm, None, user, tokens[0], codes[0]).detach()
        self.assertFalse(torch.allclose(after, before[0]))
        self.assertGreater(float(sampling_logq(after, tokens[0], 3, 2., .7, support).sum()), old)
        with adapter_off(lm):
            torch.testing.assert_close(text_logits(lm, None, user, tokens[0], codes[0]).detach(), before[0])

    def test_words_reward_and_masks(self):
        pieces = {5: '▁we', 6: '▁went', 7: '▁home', 8: 'ward', 9: '▁not'}
        tokens = [3, 3, 5, 3, 6, 3, 7, 8, 3, 2, 9, 3]
        words, times, ended, end = words_and_times(tokens, 3, 2, pieces.get, warm=2, delay=0)
        self.assertEqual(words, ['we', 'went', 'homeward'])
        self.assertEqual(times, [0., 2 / 12.5, 4 / 12.5])
        self.assertTrue(ended)
        self.assertEqual(end, 9)
        self.assertEqual(counted(torch.tensor(tokens), 2).tolist(), [True] * 10 + [False] * 2)
        self.assertFalse(words_and_times([3, 5, 3], 3, 2, pieces.get, 2, 0)[2])
        clip = {'sentences': [{'hi_start': 0., 'hi_end': 1., 'en_text': 'we went homeward'}],
                'hi_words': [{'w': 'a', 'start': 0., 'end': .5}, {'w': 'b', 'start': .5, 'end': 1.}]}
        good = R.score(clip, words, times, True)['total']
        bad = R.score(clip, words[:1], times[:1], True)['total']
        self.assertGreater(good, bad)
        self.assertIsNone(group_advantages([1., 1., 1.]))
        self.assertIsNone(group_advantages([1., 1.0008, 1.], min_spread=.05))
        self.assertIsNotNone(group_advantages([1., 1.2, 1.], min_spread=.05))
        adv = group_advantages([1., 2., 3., 4.])
        self.assertAlmostEqual(float(adv.mean()), 0., places=5)


if __name__ == '__main__':
    unittest.main()
