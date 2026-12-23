"""CPU fixtures for campaign plan and held-out generation summaries."""
import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from .campaign import commands
from .train import PreparedRows


class Campaign(unittest.TestCase):
    def test_matched_separate_control_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'splits').mkdir()
            (root/'splits/split_v1.tsv').write_text('clip_id\tside\tcorpus\tgroup_id\na\ttrain\tindicvoices\tg1\nb\ttrain\tindicvoices\tg2\ne\tdev\tindicvoices\tg3\n')
            train=root/'train';train.write_text('a\nb\n')
            ev=root/'eval';ev.write_text('e\n')
            a=argparse.Namespace(root=root,gate=root/'gate',targets=root/'targets',train_ids=train,
                eval_ids=ev,out=root/'out',steps=None,epochs=3,grad_accum=2,schedule='fast',
                seed=1773,audio_input='silence',claim_gib=70,cache=None,lr=1e-5,
                save_every=10,loss_window=20,rise_percent=0.)
            plan=commands(a)
            self.assertEqual([name for name,_ in plan],['matched','shuffled','evaluation','decision'])
            self.assertNotIn('--shuffled-targets',plan[0][1])
            self.assertIn('--shuffled-targets',plan[1][1])
            for _,cmd in plan[:2]:
                self.assertEqual(cmd[cmd.index('--steps')+1],'3')
                self.assertEqual(cmd[cmd.index('--seed')+1],'1773')
            self.assertEqual(plan[2][1].count('--adapter'),2)
            ev.write_text('a\n')
            with self.assertRaises(ValueError): commands(a)

    def test_decision_pairing_and_regression(self):
        from .decision import screen
        def arm(name,loss):
            return {'adapter':name,'rows':[{'clip_id':str(i),'group_id':str(i//2),
                'nonpad_count':10,'nonpad_nll_sum':loss*10,'empty':False,'no_end':False,
                'retention':.8,'chrf':60.,'length_ratio':1.,'repeated_trigram_excess_rate':0.,
                'reference_count':1,'first_content_minus_input_end_s':-2.,'last_content_minus_input_end_s':.1} for i in range(6)]}
        report={'status':'complete','denominator':6,'arms':[arm('BASE',2),arm('matched',1),arm('shuffled',2)]}
        self.assertEqual(screen(report,draws=100)['decision'],'ELIGIBLE_FOR_REVIEW')
        report['arms'][1]['rows'][0]['empty']=True
        self.assertEqual(screen(report,draws=100)['decision'],'HOLD')
        report['arms'][1]['rows'].pop()
        with self.assertRaises(ValueError): screen(report,draws=100)

    def test_campaign_failure_resume_and_no_gpu_on_failed_gate(self):
        import json,subprocess
        from .campaign import main
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'splits').mkdir();(root/'data200').mkdir()
            (root/'splits/split_v1.tsv').write_text('clip_id\tside\tcorpus\tgroup_id\na\ttrain\tindicvoices\tg1\nb\ttrain\tindicvoices\tg2\ne\tdev\tindicvoices\tg3\n')
            for name,text in [('train','a\nb\n'),('eval','e\n'),('targets','{}'),('data200/manifest.jsonl','{}')]:
                (root/name).write_text(text)
            gate=root/'gate';gate.write_text(json.dumps({'status':'FAIL'}))
            argv=['campaign','--root',str(root),'--gate',str(gate),'--targets',str(root/'targets'),
                  '--train-ids',str(root/'train'),'--eval-ids',str(root/'eval'),
                  '--out',str(root/'out'),'--claim-gib','70','--steps','2','--execute']
            with patch('tools.mnd_sft.campaign.team_disk_guard'),patch('sys.argv',argv),patch('tools.mnd_sft.campaign.wait_for_card') as card,patch('tools.mnd_sft.campaign.subprocess.run') as run:
                with self.assertRaises(ValueError): main()
                card.assert_not_called();run.assert_not_called()
            gate.write_text(json.dumps({'status':'PASS','clips':[{}]*5,'eos_profiles':[{}]}))
            manifest=[{'id':i,'duration':1.,'audio':i+'.wav','hi_words':[{'w':'h','start':0,'end':1}]} for i in ['a','b','e']]
            targets=[{'id':i,'hindi':{'words':['h']},'alignments':{'fast':[{'after_word':1,'en':'word'}]}} for i in ['a','b','e']]
            (root/'data200/manifest.jsonl').write_text('\n'.join(map(json.dumps,manifest)))
            (root/'targets').write_text('\n'.join(map(json.dumps,targets)))
            for i in ['a','b','e']: (root/'data200'/ (i+'.wav')).touch()

            def fail_second(cmd,**kwargs):
                out=Path(cmd[cmd.index('--out')+1]);out.mkdir(parents=True,exist_ok=True)
                if '--shuffled-targets' in cmd:
                    (out/'resume.pt').write_text('fixture')
                    raise subprocess.CalledProcessError(1,cmd)
                (out/'training.json').write_text('{}')
            with patch('tools.mnd_sft.campaign.team_disk_guard'),patch('sys.argv',argv),patch('tools.mnd_sft.campaign.wait_for_card'),patch('tools.mnd_sft.campaign.subprocess.run',side_effect=fail_second):
                with self.assertRaises(subprocess.CalledProcessError): main()
            self.assertEqual(json.loads((root/'out/status.json').read_text())['status'],'failed')
            with patch('tools.mnd_sft.campaign.team_disk_guard'),patch('sys.argv',argv+['--resume']),patch('tools.mnd_sft.campaign.wait_for_card') as card,patch('tools.mnd_sft.campaign.subprocess.run') as run:
                main()
                self.assertEqual(run.call_count,3) # resumed control, eval, CPU decision
                self.assertIn('--resume',run.call_args_list[0].args[0])
                self.assertEqual(card.call_count,2) # decision uses no GPU
            self.assertEqual(json.loads((root/'out/status.json').read_text())['status'],'complete')

    def test_control_uses_donor_target_but_recipient_audio(self):
        class Tok:
            def pad_id(self): return 0
            def encode(self,text): return [5]
        class LM:
            device='cpu';delays=[0,0,0];dep_q=1
            def _get_initial_token(self): return torch.zeros(1,3,1,dtype=torch.long)
        class Mimi:
            sample_rate=100
            def encode(self,wav): return torch.zeros(1,1,wav.shape[-1]//8,dtype=torch.long)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            manifest={'a':{'duration':1,'audio':'a.wav'},'b':{'duration':2,'audio':'b.wav'}}
            golden={'a':{'tag':'a'},'b':{'tag':'b'}}
            profile={'status':'observed-base-replay','source_clip':'observed','gap_after_last_content_frames':1,'eos_id':2}
            rows=PreparedRows(['a','b'],golden,manifest,root,Mimi(),LM(),Tok(),profile,'silence',None,target_ids={'a':'b','b':'a'})
            def codes(mimi,path,n,warm,device,decode_frames):
                self.assertEqual(path,root/'data200/a.wav')
                return torch.zeros(1,1,n,dtype=torch.long),{'bit_identical':True}
            with patch('tools.mnd_sft.train.content_schedule',return_value=([(2,5)],{})) as schedule, patch('tools.mnd_sft.train.checked_user_codes',side_effect=codes):
                row=rows[0]
            self.assertEqual(schedule.call_args.args[:2],(golden['b'],manifest['b']))
            self.assertEqual(row['targets'][0,0,2].item(),5)
            self.assertEqual(row['targets'][0,0,3].item(),2)


if __name__=='__main__': unittest.main()


class HeldoutCampaign(unittest.TestCase):
    def test_forwards_exclusions_and_all_optimizer_populations(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'splits').mkdir()
            (root/'splits/split_v1.tsv').write_text('clip_id\tside\tgroup_id\na\ttrain\tg1\nb\ttrain\tg2\ne\ttrain\tg3\ns\ttrain\tg4\n')
            for name,ids in [('train','a\nb\n'),('eval','e\n'),('smoke','s\n')]:
                (root/name).write_text(ids)
            a=argparse.Namespace(root=root,gate=root/'gate',targets=root/'targets',train_ids=root/'train',
                eval_ids=root/'eval',eval_population='heldout-train',optimizer_ids=[root/'smoke'],
                out=root/'out',steps=2,grad_accum=2,schedule='r11a',seed=1773,
                audio_input='silence',claim_gib=70,cache=None,lr=1e-5,save_every=10,loss_window=20,rise_percent=0.)
            plan=commands(a)
            for _,command in plan[:2]: self.assertIn('--exclude-ids',command)
            ev=plan[2][1]
            self.assertEqual(ev[ev.index('--population')+1],'heldout-train')
            self.assertEqual(ev.count('--training-ids'),2)
            (root/'smoke').write_text('e\n')
            with self.assertRaises(ValueError): commands(a)
