import copy
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from .runtime import assert_input_identity,checked_user_codes
from .input_controls import policy_v2
from .safety import team_disk_guard
from .quality import measurements,screen

class PolicyV2(unittest.TestCase):
    def test_input_identity_all_bits_marker_and_length(self):
        a=torch.tensor([[[1,9,2],[3,9,4]]])
        self.assertEqual(assert_input_identity(a,a.clone(),9)['marker_raw_frame'],1)
        for b in (a+1,a[...,:2],torch.zeros_like(a)):
            with self.assertRaises(ValueError): assert_input_identity(a,b,9)
        b=a.clone();b[:,1,1]=1
        with self.assertRaises(ValueError): assert_input_identity(b,b,9)
        b=a.clone();b[...,2]=9
        with self.assertRaises(ValueError): assert_input_identity(b,b,9)
        with patch('tools.mnd_sft.runtime.user_codes',side_effect=[a,a+1]):
            with self.assertRaises(ValueError): checked_user_codes(type('M',(),{'cardinality':9})(),Path('audio'),3,0,'cpu',3)

    def test_original_failure_is_retained(self):
        result={'status':'FAIL','controls':{n:{'detected':v} for n,v in [('input_end_removed',True),('input_shift_one_frame',True),('input_end_one_frame_late',False)]}}
        revised=policy_v2(result)
        self.assertEqual(revised['status'],'PASS');self.assertEqual(revised['original_v1_status'],'FAIL')
        self.assertFalse(revised['controls']['input_end_one_frame_late']['detected'])
        result['controls']['input_end_removed']['detected']=False
        self.assertEqual(policy_v2(result)['status'],'FAIL')

    def test_incomplete_disk_census_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as folder,patch('tools.mnd_sft.safety.subprocess.run',side_effect=subprocess.CalledProcessError(1,['du'],stderr='Permission denied')):
            with self.assertRaisesRegex(ValueError,'incomplete directory census.*Permission denied'): team_disk_guard(folder)

    def test_straddling_zero_is_not_demonstrated_damage(self):
        values=measurements('one two three four',[['one two three four']])
        base={str(i):{**values,'group_id':str(i),'first_content_minus_input_end_s':-2.,'last_content_minus_input_end_s':0.} for i in range(3)}
        # A positive mean and negative lower bound distinguishes repetition's lower-bound rule;
        # a negative mean and positive upper bound distinguishes chrF's upper-bound rule.
        for field,delta in [('chrf',[-4,-4,5]),('repeated_trigram_excess_rate',[-.05,.04,.04])]:
            changed=copy.deepcopy(base)
            for i,d in enumerate(delta): changed[str(i)][field]+=d
            result=screen(base,changed)
            key='chrf_damage' if field=='chrf' else 'repeated_trigrams'
            self.assertTrue(result['checks'][key])

    def test_v2_gate_cannot_relabel_old_failure(self):
        from .test_gate_policy import receipt
        from .gate_policy import completed,POLICY_V2
        g=receipt()
        for row in g['clips']:
            row['input_alignment_controls']['controls']['input_end_one_frame_late'].update(detected=False,comparison={'max_abs_logp_delta':.01})
        with self.assertRaises(ValueError): completed(g)
        g['controls_policy']=POLICY_V2
        with self.assertRaises(ValueError): completed(g)
        g['input_identity_policy']='exact-every-prepared-row-v1'
        completed(g)
        g['clips'][0]['input_alignment_controls']['controls']['input_shift_one_frame']['comparison']['max_abs_logp_delta']=.5
        with self.assertRaises(ValueError): completed(g)

    def test_reuse_requires_identical_sources_and_artifacts(self):
        import json
        from .sequence import reuse_fp32
        from .replay_ids import WORST_TWO
        from .runtime import digest
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);src=root/'src';src.mkdir();dst=root/'out'
            gate={'status':'PASS','source_hashes':{'a':'same'},'artifacts':{}}
            for clip in WORST_TWO:
                file=src/(clip+'.pt');file.write_bytes(b'authored fixture');gate['artifacts'][clip]=digest(file)
            (src/'gate.json').write_text(json.dumps(gate))
            with patch('tools.mnd_sft.sequence.verify_numerical'):
                self.assertFalse(reuse_fp32(src,dst,{'a':'changed'}));self.assertFalse(dst.exists())
                self.assertTrue(reuse_fp32(src,dst,{'a':'same'}))
                (src/(WORST_TWO[0]+'.pt')).write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'artifact differs'): reuse_fp32(src,root/'bad',{'a':'same'})
