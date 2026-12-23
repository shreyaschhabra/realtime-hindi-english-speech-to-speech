import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from .safety import team_disk_guard
from .sequence import plan,verify_stage

class LaunchGuards(unittest.TestCase):
    def test_team_quota_and_free_disk_both_apply(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch('tools.mnd_sft.safety.subprocess.run',return_value=SimpleNamespace(stdout='485000000000\tteam\n')) as du,patch('tools.mnd_sft.safety.shutil.disk_usage',return_value=SimpleNamespace(free=20_000_000_000)):
                receipt=team_disk_guard(Path(folder))
                self.assertEqual(receipt['remaining_bytes'],15_000_000_000)
                self.assertEqual(du.call_args.args[0],['du','-s','-B1','--',folder])
            with patch('tools.mnd_sft.safety.subprocess.run',return_value=SimpleNamespace(stdout='485000000001\tteam\n')):
                with self.assertRaises(ValueError): team_disk_guard(Path(folder))
    def test_training_only_plan_has_no_override(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            a=SimpleNamespace(root=root,out=root,r11a_targets=root/'t',eval_targets=root/'e',smoke_ids=root/'s',pilot_ids=root/'p',eval_ids=root/'v',pilot_steps=100,claim_gib=70,schedule='r11a',seed=1773,audio_input='silence',cache=None,grad_accum=8,lr=1e-5,loss_window=20,rise_percent=0.,training_only=True,heldout_exclusions=root/'all881')
            stages=plan(a)
            self.assertIn('--training-only',stages[-1][1])
            self.assertIn('--heldout-exclusions',stages[-1][1])
            self.assertIn(str(root/'all881'),stages[2][1])
