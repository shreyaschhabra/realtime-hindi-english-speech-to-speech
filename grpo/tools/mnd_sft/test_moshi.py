"""CPU integration against installed Moshi, no checkpoint files or CUDA."""
import unittest
import tempfile
import copy
import torch
from moshi.models import LMModel, LMGen
from .replay import capture, verify
from .adapters import attach
from .trainer import train_prepared


class ReplayTest(unittest.TestCase):
    def test_random_moshi_roundtrip(self):
        torch.manual_seed(1773)
        lm=LMModel(delays=[0,1,2,0,1], n_q=4, dep_q=2, card=16,
                   text_card=24, dim=16, num_heads=2, num_layers=1,
                   depformer_weights_per_step=True, depformer_dim=16, depformer_num_heads=2, depformer_num_layers=1,
                   gating='silu', context=64, device='cpu', dtype=torch.float32).eval()
        user=torch.randint(0,16,(1,2,12))
        trace={}
        generated,inputs,text,audio=capture(lm,LMGen,{},None,user,3,diagnostics=trace)
        result=verify(lm,generated,user,inputs,text,audio,None,3,1e-5,torch.cat(trace["hidden"],1))
        self.assertEqual(result["status"],"PASS")
        self.assertEqual(result["fp32_head"]["status"],"PASS")
        corrupted=text.clone()
        corrupted[...,0]+=1.
        failed=verify(lm,generated,user,inputs,corrupted,audio,None,3,1e-5)
        self.assertEqual(failed["status"],"FAIL")
        self.assertIn("audio",failed)
        self.assertGreater(failed["text_raw"]["max_abs_logp_delta"],.05)
        self.assertTrue(result['input_reconstruction_exact'])
        with tempfile.TemporaryDirectory() as d:
            row={'inputs':inputs,'targets':generated[:,:1], 'mask':torch.ones_like(generated[:,:1],dtype=torch.bool)}
            row['targets']=row['targets'].clone()
            row['targets'][...,0]=3
            base_model=copy.deepcopy(lm)
            result=train_prepared(lm,[row,row,row],None,d+'/run',{'vk1_status':'PASS','timing_contract':'authored random test fixture','pad_id':3},steps=2,accum=2,rank=2,alpha=2,save_every=1)
            self.assertEqual(result['audio_loss_weight'],0)
            self.assertTrue(__import__('pathlib').Path(d+'/run/adapter-step-000001.pt').exists())
            self.assertIn('pad_mean_nll',result['history'][1])
            self.assertIn('nonpad_mean_nll',result['history'][1])
            self.assertEqual(result['seed'],1773)
            import random
            expected=list(range(3));random.Random(1773).shuffle(expected)
            self.assertEqual(result['row_orders'][0],expected)
            first=result['history'][1]
            self.assertGreater(first['pad_count'],0)
            self.assertGreater(first['nonpad_count'],0)
            combined=(first['pad_nll_sum']+first['nonpad_nll_sum'])/(first['pad_count']+first['nonpad_count'])
            self.assertAlmostEqual(first['loss'],combined,places=5)
            self.assertEqual(result['history'][0]['base_loss'],result['history'][0]['loss'])
            metadata={'vk1_status':'PASS','timing_contract':'authored random test fixture','pad_id':3}
            resumed=copy.deepcopy(base_model)
            continued=train_prepared(resumed,[row,row,row],None,d+'/run',metadata,steps=4,accum=2,rank=2,alpha=2,save_every=1,resume=d+'/run/resume.pt')
            full=train_prepared(base_model,[row,row,row],None,d+'/full',metadata,steps=4,accum=2,rank=2,alpha=2,save_every=1)
            self.assertEqual(continued['history'],full['history'])
            self.assertEqual(continued['row_orders'],full['row_orders'])
            left=torch.load(d+'/run/adapter.pt',weights_only=True)['adapters']
            right=torch.load(d+'/full/adapter.pt',weights_only=True)['adapters']
            for key in left: torch.testing.assert_close(left[key],right[key],rtol=0,atol=0)



if __name__=='__main__':
    unittest.main()
