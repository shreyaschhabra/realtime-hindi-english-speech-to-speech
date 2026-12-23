"""CPU checks for the GRPO loop helpers fixed after the red-team review (hub 9b61, 2 Dec 2026)."""
import math
import unittest

import torch

from . import grpo_train as G


def rows(counts, corpus='indicvoices', chrf=50., text='a b c d', empty=0, no_end=0):
    return {f'c{i}': {'word_count': n, 'chrf': chrf, 'text': text, 'empty': empty if n == 0 else 0,
                      'no_end': no_end, 'retention': .5, 'corpus': corpus if i % 2 == 0 else 'vaani'}
            for i, n in enumerate(counts)}


class Helpers(unittest.TestCase):
    def test_advantages_drop_missing_nonfinite_and_flat_groups(self):
        self.assertIsNone(G.group_advantages([1., None, 2., 3.]))
        self.assertIsNone(G.group_advantages([1., float('nan'), 2., 3.]))
        self.assertIsNone(G.group_advantages([1., float('inf'), 2., 3.]))
        self.assertIsNone(G.group_advantages([2., 2., 2., 2.]))
        self.assertIsNone(G.group_advantages([1., 1.01, 1., 1.], min_spread=.05))

    def test_sd_floor_keeps_judge_noise_small(self):
        tiny = G.group_advantages([1., 1.1, 1., 1.1], sd_floor=1.)
        raw = G.group_advantages([1., 1.1, 1., 1.1], sd_floor=0.)
        self.assertLess(float(tiny.abs().max()), .1)
        self.assertGreater(float(raw.abs().max()), .9)

    def test_loss_mask_skips_warm_prefix_and_stops_after_end_token(self):
        eos = 2
        tokens = torch.tensor([3, 3, 7, 8, 3, eos, 3, 3])
        mask = G.loss_mask(tokens, eos, warm=2)
        self.assertEqual(mask.tolist(), [False, False, True, True, True, True, False, False])

    def test_token_outside_support_is_dropped_not_nan(self):
        old = torch.tensor([-1., float('-inf'), -2.])
        new = torch.tensor([-1.1, float('-inf'), -2.])
        ref = torch.tensor([-1., -3., -2.])
        mask = torch.tensor([True, True, True])
        o, n, r, valid, dropped = G.finite_terms(old, new, ref, mask)
        self.assertEqual(dropped, 1)
        self.assertEqual(valid.tolist(), [True, False, True])
        self.assertTrue(torch.isfinite((n - o).exp()).all())

    def test_gate_passes_a_harmless_checkpoint(self):
        base, new = rows([10] * 10), rows([10] * 10)
        _, failures = G.gate_verdict(new, base)
        self.assertEqual(failures, [])

    def test_gate_catches_loss_verbosity_and_chrf(self):
        base = rows([10] * 10)
        _, f = G.gate_verdict(rows([4, 4] + [10] * 8), base)
        self.assertTrue(any('lost half' in x for x in f))
        _, f = G.gate_verdict(rows([20] * 10), base)
        self.assertTrue(any('above 1.3' in x for x in f))
        _, f = G.gate_verdict(rows([10] * 10, chrf=40.), base)
        self.assertTrue(any('chrF' in x for x in f))

    def test_two_empty_base_clips_do_not_count_as_lost(self):
        base = rows([0, 0] + [10] * 8, empty=1)
        new = rows([0, 0] + [10] * 8, empty=1)
        s, failures = G.gate_verdict(new, base)
        self.assertEqual(s['lost_half'], 0)
        self.assertEqual(failures, [])

    def test_gate_catches_repeated_trigrams_and_per_corpus_loss(self):
        base = rows([10] * 10)
        loops = rows([10] * 10, text='go to go to go to go to go to go to')
        _, f = G.gate_verdict(loops, base)
        self.assertTrue(any('trigram' in x for x in f))
        mixed = rows([10] * 10)
        for c, r in mixed.items():
            if r['corpus'] == 'vaani':
                r['word_count'] = 7   # one corpus loses 30% while the total stays above 0.9
        s, f = G.gate_verdict(mixed, base)
        self.assertTrue(any('on vaani' in x for x in f), (s, f))

    def test_gate_catches_early_eos(self):
        base = rows([10] * 20)
        new = rows([10] * 20)
        for c in list(new)[:4]:
            new[c]['end_minus_input_end_s'] = -2.0     # ended 2 s before the speaker did
        for c in base:
            base[c]['end_minus_input_end_s'] = 1.5
        s, f = G.gate_verdict(new, base)
        self.assertEqual(s['early_eos_up'], 4)
        self.assertTrue(any('early EOS' in m for m in f))
        for c in list(new)[:4]:
            new[c]['end_minus_input_end_s'] = 1.0
        self.assertEqual(G.gate_verdict(new, base)[0]['early_eos_up'], 0)

    def test_gate_set_is_stratified(self):
        ids = [f'i{k}' for k in range(10)] + [f'v{k}' for k in range(10)]
        corpus = {c: ('indicvoices' if c[0] == 'i' else 'vaani') for c in ids}
        pick = G.stratified(ids, corpus, 6)
        self.assertEqual(sum(c[0] == 'i' for c in pick), 3)
        self.assertEqual(sum(c[0] == 'v' for c in pick), 3)


if __name__ == '__main__':
    unittest.main()
