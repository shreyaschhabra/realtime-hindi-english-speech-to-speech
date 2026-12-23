"""Authored regressions for the capture decoder, control receipt and step scoring; no checkpoint."""
import json
import tempfile
import unittest
import wave
from pathlib import Path

import torch

from . import positive_control as pc
from .capture import output_frames, write_wav
from .decode_capture import open_run, finished
from .nll_checkpoints import find_adapters, check_adapter, paired_nll, summarise
from .runtime import digest


class Capture(unittest.TestCase):
    def test_output_frames_stop_at_end_token(self):
        frames = torch.tensor([[[3, 7, 3, 8, 2, 9], [0, 0, 0, 0, 0, 0]]])
        out = output_frames(frames, pad=3, eos=2)
        self.assertEqual(out['eos_output_frame'], 4)
        self.assertEqual(out['content_frames'], [[1, 7], [3, 8]])
        self.assertEqual(output_frames(None, 3, 2), {'frame_count': 0, 'eos_output_frame': None, 'content_frames': []})

    def test_wav_roundtrip_and_clipping(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'a.b-c.wav'
            share = write_wav(path, torch.tensor([0., .5, 2., -2.]), 24000)
            self.assertEqual(share, .5)
            with wave.open(str(path)) as f:
                self.assertEqual((f.getframerate(), f.getnframes(), f.getsampwidth()), (24000, 4, 2))

    def test_resume_only_same_run_and_intact_files(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'out'
            open_run(out, {'x': 1})
            open_run(out, {'x': 1})
            with self.assertRaises(ValueError):
                open_run(out, {'x': 2})
            arm = out / 'base'
            self.assertIsNone(finished(arm, 'c'))
            (arm / 'rows').mkdir(parents=True)
            (arm / 'a').write_bytes(b'a')
            (arm / 'b').write_bytes(b'b')
            row = {'wav_file': 'a', 'wav_sha256': digest(arm / 'a'),
                   'codes_file': 'b', 'codes_sha256': digest(arm / 'b')}
            (arm / 'rows/c.json').write_text(json.dumps(row))
            self.assertEqual(finished(arm, 'c'), row)
            (arm / 'a').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                finished(arm, 'c')


class Control(unittest.TestCase):
    refs = [{str(i): ['We met them in the morning.', f'Then the children walked back to school number {i}.']
             for i in range(20)}] * 2
    rows = {str(i): {'text': f'We met them in the morning. Then the children walked back to school number {i}.'}
            for i in range(20)}
    groups = {str(i): 'g' + str(i) for i in range(20)}

    def test_gate_rule_passes_copy_and_fails_cut(self):
        result = pc.gate_rule(self.rows, self.refs, self.groups)
        self.assertTrue(result['unchanged_passes'])
        self.assertTrue(result['cut_fails'])
        self.assertTrue(result['passed'])
        # nothing to cut: one sentence repeated as its own tail cannot be damaged
        blank = {i: {'text': 'zzzz qqqq'} for i in self.rows}
        self.assertFalse(pc.gate_rule(blank, self.refs, self.groups)['passed'])

    def test_receipt_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            refs = [root / 'a', root / 'b']
            for n, path in enumerate(refs):
                path.write_text(str(n))
            split = root / 'split'
            split.write_text('s')
            good = {'format': pc.RECEIPT, 'passed': True, 'code': pc.code_hashes(),
                    'references': [digest(p) for p in refs], 'split': digest(split),
                    'modes': {'default_s1': {'passed': True}, 'pad2_greedy': {'passed': True}}}
            path = root / 'receipt.json'
            path.write_text(json.dumps(good))
            pc.check(path, refs, split)
            for key, value in [('passed', False), ('code', {}), ('references', ['x', 'y']), ('split', 'x'),
                               ('modes', {'default_s1': {'passed': True}}), ('format', 'other')]:
                path.write_text(json.dumps({**good, key: value}))
                with self.assertRaises(ValueError, msg=key):
                    pc.check(path, refs, split)
            with self.assertRaises(FileNotFoundError):
                pc.check(root / 'none', refs, split)


class Steps(unittest.TestCase):
    def test_one_checkpoint_per_step(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / 'a', Path(folder) / 'b'
            a.mkdir(), b.mkdir()
            (a / 'adapter-step-000100.pt').touch()
            (b / 'adapter-step-000200.pt').touch()
            self.assertEqual(list(find_adapters([a, b], [100, 200])), [100, 200])
            with self.assertRaises(ValueError):
                find_adapters([a, b], [300])
            (b / 'adapter-step-000100.pt').touch()
            with self.assertRaises(ValueError):
                find_adapters([a, b], [100])

    def test_adapter_attestation(self):
        meta = {'identities': {}, 'step': 100, 'shuffled_targets': False, 'source_sha256': {'a': 'b'},
                'schedule': 'r11a', 'audio_input': 'silence', 'list_sha256': 'train',
                'exclusion_sha256': {'p': 'held'}}
        kwargs = dict(step=100, shuffled=False, identity={}, gate={'source_hashes': {'a': 'b'}},
                      schedule='r11a', audio_input='silence', training_hashes=['train'], heldout_hash='held')
        saved = {'format': 'mnd-temporal-lora-v1', 'metadata': meta}
        check_adapter(saved, **kwargs)
        for key, value in [('step', 200), ('shuffled_targets', True), ('source_sha256', {}),
                           ('list_sha256', 'other'), ('exclusion_sha256', {})]:
            with self.assertRaises(ValueError, msg=key):
                check_adapter({**saved, 'metadata': {**meta, key: value}}, **kwargs)

    def test_choice_is_lowest_then_earliest(self):
        def arm(v):
            return [{'clip_id': str(i), 'group_id': str(i % 3), 'nonpad_count': 2, 'nonpad_nll_sum': 2 * v,
                     'pad_count': 1, 'pad_nll_sum': .1} for i in range(9)]
        arms = {'base': arm(5.), 'matched-100': arm(3.), 'matched-200': arm(2.), 'matched-300': arm(2.),
                'shuffled-100': arm(3.5), 'shuffled-200': arm(2.5), 'shuffled-300': arm(1.5)}
        result = summarise(arms, [100, 200, 300])
        self.assertEqual(result['chosen_step'], 200)
        self.assertTrue(result['chosen_beats_shuffled'])
        self.assertAlmostEqual(result['steps'][0]['matched_minus_base']['delta'], -2.)
        self.assertFalse(summarise(arms, [300])['chosen_beats_shuffled'])
        with self.assertRaises(ValueError):
            paired_nll(arm(1.), arm(1.)[1:])


if __name__ == '__main__':
    unittest.main()
