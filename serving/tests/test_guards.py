#!/usr/bin/env python3
"""CPU checks of the logit rules (no model). Run: python3 tests/service/test_guards.py"""
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from guards import Guard

PAD, EOS = 3, 2


def logits(**scores):
    x = torch.full((1, 1, 1, 8), -20.0)
    for name, value in scores.items():
        x[0, 0, 0, {"pad": PAD, "eos": EOS, "w": 5, "v": 6}[name]] = value
    return x


def pick(guard, x):
    guard(x)
    return int(x[0, 0, 0].argmax())


class Rules(unittest.TestCase):
    def test_end_blocked_until_marker(self):
        g = Guard(PAD, EOS, min_conf=0)
        self.assertEqual(pick(g, logits(eos=9.0, w=1.0)), 5)
        self.assertEqual(g.counts["blocked_end"], 1)
        x = logits(eos=9.0, w=1.0)
        g(x)
        self.assertEqual(float(x[0, 0, 0, EOS]), float("-inf"))
        g.input_ended = True
        self.assertEqual(pick(g, logits(eos=9.0, w=1.0)), EOS)
        g.reset()
        self.assertFalse(g.input_ended)
        self.assertEqual(Guard(PAD, EOS, min_conf=0, block_early_end=False).counts["blocked_end"], 0)

    def test_unsure_word_waits_only_before_marker_and_not_forever(self):
        unsure = lambda: logits(pad=-0.1, **{"w": 0.0})
        g = Guard(PAD, EOS, min_conf=0.6, max_hold=2)  # best word has probability about 0.52
        self.assertEqual([pick(g, unsure()) for _ in range(4)], [PAD, PAD, 5, PAD])
        g.reset()
        g.input_ended = True
        self.assertEqual(pick(g, unsure()), 5)
        low = Guard(PAD, EOS, min_conf=0.05)
        self.assertEqual(pick(low, unsure()), 5)  # a very low cut-off leaves ordinary words alone
        self.assertEqual(low.counts["unsure_wait"], 0)

    def test_pad_penalty_and_confidence_from_raw_scores(self):
        g = Guard(PAD, EOS, pad_penalty=2.0, min_conf=0.2)
        # penalty makes the word win, but its own probability is about 0.12: wait
        self.assertEqual(pick(g, logits(pad=2.0, w=0.0)), PAD)
        g.input_ended = True
        self.assertEqual(pick(g, logits(pad=1.0, w=0.0)), 5)

    def test_rejects_bad_settings(self):
        with self.assertRaises(ValueError):
            Guard(PAD, EOS, min_conf=1.0)


if __name__ == "__main__":
    unittest.main()
