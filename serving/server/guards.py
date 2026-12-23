"""Rules applied to the text logits at every step (Part A decisions, 1 Dec). Untested on the real model.

  1. End guard: the end token cannot be chosen until the input end marker has been fed to the model.
  2. Unsure wait: before the marker only, if the word about to be preferred has probability below min_conf, wait
     (force PAD). At most max_hold frames in a row, so a long unsure stretch cannot stall the output.
After the marker neither rule acts: the model is left to finish the sentence.
"""
import torch


class Guard:
    def __init__(self, pad, eos, pad_penalty=0.0, min_conf=0.05, max_hold=12, block_early_end=True):
        if not 0.0 <= min_conf < 1.0 or max_hold < 0:
            raise ValueError("min_conf must be in [0, 1) and max_hold must not be negative")
        self.pad, self.eos, self.pad_penalty = pad, eos, float(pad_penalty)
        self.min_conf, self.max_hold, self.block_early_end = float(min_conf), int(max_hold), bool(block_early_end)
        self.reset()

    def reset(self):
        self.input_ended = False
        self.run = 0
        self.counts = {"blocked_end": 0, "unsure_wait": 0}

    def __call__(self, logits):
        """logits: [1, 1, 1, vocabulary], changed in place."""
        row = logits[0, 0, 0]
        before = not self.input_ended
        # probability from the model's own scores, before any change made here
        prob = torch.softmax(row.float(), -1) if before and self.min_conf > 0 else None
        if before and self.block_early_end:
            if int(row.argmax()) == self.eos:
                self.counts["blocked_end"] += 1
            row[self.eos] = float("-inf")
        if self.pad_penalty:
            row[self.pad] -= self.pad_penalty
        if prob is None:
            return
        best = int(row.argmax())
        if best > self.pad and float(prob[best]) < self.min_conf and self.run < self.max_hold:
            kept = row[self.pad].clone()
            row.fill_(float("-inf"))
            row[self.pad] = kept
            self.run += 1
            self.counts["unsure_wait"] += 1
        else:
            self.run = 0
