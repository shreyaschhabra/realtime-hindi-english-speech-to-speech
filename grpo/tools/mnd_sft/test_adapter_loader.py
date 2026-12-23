"""Authored tiny-Moshi loader checks; not real-checkpoint parity evidence."""
import copy
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch
from moshi.models import LMModel, LMGen
from .adapters import attach, load, save
from .evaluate import generate
from .replay import capture
from .trainer import row_loss


class Loader(unittest.TestCase):
    def model(self):
        torch.manual_seed(71)
        return LMModel(delays=[0,1,2,0,1], n_q=4,dep_q=2,card=16,text_card=24,
                       dim=16,num_heads=2,num_layers=1,depformer_weights_per_step=True,
                       depformer_dim=16,depformer_num_heads=2,depformer_num_layers=1,
                       gating='silu',context=64,device='cpu',dtype=torch.float32).eval()

    def test_three_authored_clips_zero_adapter_reload_parity(self):
        base=self.model(); source=copy.deepcopy(base); attach(source,rank=2,alpha=2)
        meta={'identities':{'fixture':'tiny'},'schedule':'fast','audio_input':'silence','rank':2,'alpha':2}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'zero.pt';save(source,path,meta)
            loaded=copy.deepcopy(base)
            load(loaded,path,identities=meta['identities'],schedule='fast',audio_input='silence')
            for seed in (1,2,3):
                torch.manual_seed(seed);user=torch.randint(0,16,(1,2,12+seed))
                generated,inputs,_,_=capture(base,LMGen,{},None,user,3)
                row={'inputs':inputs,'targets':generated[:,:1],'mask':torch.ones_like(generated[:,:1],dtype=torch.bool)}
                with torch.no_grad():
                    torch.testing.assert_close(row_loss(base,row,None),row_loss(loaded,row,None),rtol=0,atol=0)
                    self.assertEqual(generate(base,SimpleNamespace(lm_gen_config={}),None,user,3),
                                     generate(loaded,SimpleNamespace(lm_gen_config={}),None,user,3))

    def test_invalid_payload_does_not_change_model(self):
        base=self.model();source=copy.deepcopy(base);attach(source,rank=2,alpha=2)
        meta={'identities':{'fixture':'tiny'},'schedule':'fast','audio_input':'silence','rank':2,'alpha':2}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'adapter.pt';save(source,path,meta)
            good=torch.load(path,weights_only=True)
            key=next(iter(good['adapters']))
            for corruption in ('shape','nan','identity','alpha'):
                payload=copy.deepcopy(good)
                if corruption=='shape': payload['adapters'][key]=torch.zeros(1)
                if corruption=='nan': payload['adapters'][key].fill_(float('nan'))
                if corruption=='identity': payload['metadata']['identities']={}
                if corruption=='alpha': payload['metadata']['alpha']=float('inf')
                torch.save(payload,path)
                before={k:v.clone() for k,v in base.state_dict().items()}
                with self.assertRaises(ValueError):
                    load(base,path,identities=meta['identities'],schedule='fast',audio_input='silence')
                self.assertEqual(set(before),set(base.state_dict()))
                for name,value in before.items(): torch.testing.assert_close(value,base.state_dict()[name],rtol=0,atol=0)
