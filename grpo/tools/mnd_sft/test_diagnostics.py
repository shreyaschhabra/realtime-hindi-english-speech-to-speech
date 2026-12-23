"""Authored saved-tensor controls; no checkpoint or GPU required."""
import tempfile
import unittest
import torch
from .core import selected_logp
from .diagnostics import compare, nll_comparison
from .adapter_blend import blended_deltas


class Controls(unittest.TestCase):
    def test_alignment_negative_controls(self):
        # PAD=0, end=2; two words followed by end marker then PAD.
        targets=torch.tensor([[[0,1,3,2,0,0]]])
        logits=torch.full((1,1,6,4),-4.)
        logits.scatter_(-1,targets.unsqueeze(-1),4.)
        reference=selected_logp(logits,targets)
        self.assertEqual(compare(reference,reference,.05)['status'],'PASS')
        shifted=torch.roll(targets,1,-1)
        removed=targets.clone();removed[...,3]=0
        late=targets.clone();late[...,3]=0;late[...,4]=2
        for name,changed in [('shift',shifted),('removed_end',removed),('late_end',late)]:
            with self.subTest(name=name):
                result=compare(selected_logp(logits,changed),reference,.05,targets=changed,pad=0)
                self.assertEqual(result['status'],'FAIL')
                self.assertTrue(result['exceedances_0_05'])
                nll=nll_comparison(selected_logp(logits,changed),reference,scope='authored alignment corruption')
                self.assertTrue(nll['reference_positive_finite'])
                self.assertFalse(nll['below_proposed_0_5_percent'])
                self.assertGreater(result['max_abs_logp_delta'],.05)

    def test_eval_population_and_offsets(self):
        from pathlib import Path
        from .evaluate import heldout_ids,generation_metrics
        with tempfile.TemporaryDirectory() as folder:
            ids=Path(folder)/'ids';split=Path(folder)/'split'
            ids.write_text('a\n')
            split.write_text('clip_id\tside\tcorpus\tgroup_id\na\tdev\tindicvoices\tg1\nb\ttrain\tindicvoices\tg2\n')
            self.assertEqual(heldout_ids(ids,split),['a'])
            split.write_text(split.read_text().replace('g2','g1'))
            with self.assertRaises(ValueError): heldout_ids(ids,split)
        metrics=generation_metrics([0,0,3,4,2,0],0,2,lambda ids:'two words',duration=0,warm=1,delay=1)
        self.assertEqual(metrics['word_count'],2)
        self.assertEqual(metrics['end_minus_input_end_s'],2/12.5)
        self.assertFalse(metrics['no_end'])
        self.assertEqual(metrics['ending_marker_count'],1)
        empty=generation_metrics([0]*4,0,2,lambda ids:'',duration=1,warm=1,delay=0)
        self.assertTrue(empty['empty']);self.assertTrue(empty['no_end'])

    def test_fixed_shuffled_control(self):
        from .train import shuffled_targets
        ids=['a','b','c','d']
        mapping=shuffled_targets(ids,1773)
        self.assertEqual(mapping,shuffled_targets(ids,1773))
        self.assertEqual(set(mapping.values()),set(ids))
        self.assertTrue(all(k!=v for k,v in mapping.items()))
        for invalid in ([],['a'],['a','a']):
            with self.assertRaises(ValueError): shuffled_targets(invalid,1)

    def test_model_logit_control_contract(self):
        from .diagnostics import alignment_controls
        targets=torch.tensor([[[0,1,3,2,0,0]]])
        logits=torch.full((1,1,6,4),-4.)
        logits.scatter_(-1,targets.unsqueeze(-1),4.)
        self.assertEqual(alignment_controls(logits,targets,pad=0,eos=2)['status'],'PASS')
        self.assertEqual(alignment_controls(torch.zeros_like(logits),targets,pad=0,eos=2)['status'],'FAIL')
        self.assertEqual(alignment_controls(logits,torch.zeros_like(targets),pad=0,eos=2)['status'],'FAIL')

    def test_split_membership(self):
        from pathlib import Path
        from .train import assert_locked_train
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'split.tsv'
            path.write_text('clip_id\tside\na\ttrain\nb\tdev\n')
            assert_locked_train(['a'],path)
            for ids in (['b'],['missing']):
                with self.assertRaises(ValueError): assert_locked_train(ids,path)
            path.write_text('clip_id\tside\na\ttrain\na\ttrain\n')
            with self.assertRaises(ValueError): assert_locked_train(['a'],path)

    def test_operational_guards(self):
        from .safety import loss_guard, memory_guard
        loss_guard([2.,.5,2.],1.,2)
        for values in ([2.,2.],[float('nan')],[float('inf')]):
            with self.assertRaises(ValueError): loss_guard(values,1.,2)
        with self.assertRaises(ValueError): memory_guard('cpu',10)

    def test_frame_correlation(self):
        result=compare(torch.tensor([[[0.,1.,2.,3.]]]),torch.zeros(1,1,4),.05)
        self.assertAlmostEqual(result['abs_delta_frame_pearson'],1.,places=6)

    def test_saved_adapter_blend(self):
        torch.manual_seed(13)
        a,b=torch.randn(2,4),torch.randn(3,2)
        saved={'format':'mnd-temporal-lora-v1','metadata':{'rank':2,'alpha':4},
               'adapters':{'transformer.fixture.a':a,'transformer.fixture.b':b}}
        with tempfile.TemporaryDirectory() as directory:
            path=directory+'/adapter.pt';torch.save(saved,path)
            loaded=torch.load(path,weights_only=True)
        full=b@a*2
        for fraction in (.25,.5,.75):
            delta=blended_deltas(loaded,fraction)['transformer.fixture']
            factors=blended_deltas(loaded,fraction,mode='factors')['transformer.fixture']
            torch.testing.assert_close(delta,full*fraction)
            torch.testing.assert_close(factors,(b*fraction)@(a*fraction)*2)
            self.assertFalse(torch.allclose(delta,factors))
            x=torch.randn(5,4);base=torch.randn(3,4)
            torch.testing.assert_close(x@(base+delta).T,x@base.T+fraction*(x@full.T))

if __name__=='__main__': unittest.main()
