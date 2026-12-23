"""CPU-only sequence order and hard stop gates."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from .sequence import plan,verify_stage


class Sequence(unittest.TestCase):
    def test_failed_first_receipt_never_launches_smoke(self):
        from unittest.mock import patch
        from .sequence import main
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'out'
            (root/'splits').mkdir();(root/'data200').mkdir()
            for name in ['targets','devtargets','smoke','pilot','eval','splits/split_v1.tsv','data200/manifest.jsonl']:
                (root/name).write_text('a\nb\n')
            argv=['sequence','--root',str(root),'--out',str(out),'--r11a-targets',str(root/'targets'),
                  '--eval-targets',str(root/'devtargets'),'--smoke-ids',str(root/'smoke'),
                  '--pilot-ids',str(root/'pilot'),'--eval-ids',str(root/'eval'),
                  '--pilot-steps','200','--claim-gib','70','--execute']
            def failed_receipt(command,**kwargs):
                (out/'fp32').mkdir()
                (out/'fp32/gate.json').write_text(json.dumps({'status':'FAIL'}))
            with patch('tools.mnd_sft.sequence.team_disk_guard'),patch('sys.argv',argv),patch('tools.mnd_sft.sequence.validate_population_inputs'),patch('tools.mnd_sft.sequence.validate_inputs'),patch('tools.mnd_sft.train.assert_locked_train'),patch('tools.mnd_sft.evaluate.heldout_ids'),patch('tools.mnd_sft.sequence.wait_for_card'),patch('tools.mnd_sft.sequence.subprocess.run',side_effect=failed_receipt) as run:
                with self.assertRaises(ValueError): main()
                self.assertEqual(run.call_count,1)
            status=json.loads((out/'status.json').read_text())
            self.assertEqual(status['stage'],'fp32');self.assertEqual(status['status'],'FAIL')
            self.assertFalse((out/'smoke').exists())

    def test_order_target_identity_and_diagnostic_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            a=argparse.Namespace(root=out,out=out,r11a_targets=out/'r11A.jsonl',eval_targets=out/'dev.jsonl',
                smoke_ids=out/'smoke.txt',pilot_ids=out/'pilot.txt',eval_ids=out/'dev.txt',
                pilot_steps=200,claim_gib=70,schedule='fast',seed=1773,audio_input='silence',cache=None,
                grad_accum=8,lr=1e-5,loss_window=20,rise_percent=0.)
            stages=plan(a)
            self.assertEqual([name for name,_ in stages],['fp32','controls','smoke','pilot'])
            for _,cmd in stages[2:]:
                self.assertEqual(cmd[cmd.index('--targets')+1],str(a.r11a_targets))
                self.assertNotIn('--override',cmd)
            (out/'fp32').mkdir()
            from .test_gate_policy import receipt
            gate=receipt();gate['status']='FAIL'
            path=out/'fp32/gate.json';path.write_text(json.dumps(gate))
            with self.assertRaises(ValueError): verify_stage('fp32',out)
            gate['status']='PASS';path.write_text(json.dumps(gate))
            verify_stage('fp32',out)
            gate['clips'][1]['text_raw']['max_abs_logp_delta']=.051
            path.write_text(json.dumps(gate))
            with self.assertRaises(ValueError): verify_stage('fp32',out)
            command=stages[0][1]
            self.assertIn('--text-gate-only',command)
            self.assertEqual(command[command.index('--clips')+1],'2')
            from .replay_ids import WORST_TWO
            self.assertEqual(command[command.index('--clip-ids')+1:command.index('--clip-ids')+3],list(WORST_TWO))
