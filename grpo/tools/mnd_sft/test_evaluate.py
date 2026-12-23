"""Real tiny Moshi evaluator integration, with authored codes and no checkpoint."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from moshi.models import LMModel,LMGen
from .adapters import attach,save
from .replay import capture
from .evaluate import main,generate


class Evaluation(unittest.TestCase):
    def test_three_arms_reload_and_real_generation(self):
        torch.manual_seed(3)
        lm=LMModel(delays=[0,1,2,0,1],n_q=4,dep_q=2,card=16,text_card=24,
                   dim=16,num_heads=2,num_layers=1,depformer_weights_per_step=True,
                   depformer_dim=16,depformer_num_heads=2,depformer_num_layers=1,
                   gating='silu',context=64,device='cpu',dtype=torch.float32).eval()
        user=torch.randint(0,16,(1,2,12))
        generated,inputs,_,_=capture(lm,LMGen,{},None,user,3)
        self.assertEqual(generate(lm,SimpleNamespace(lm_gen_config={}),None,user,3),generated[0,0].tolist())
        row={'inputs':inputs,'targets':generated[:,:1],'mask':torch.ones_like(generated[:,:1],dtype=torch.bool)}
        class Rows(list): pass
        class Tok:
            def pad_id(self): return 3
            def eos_id(self): return 2
            def decode(self,ids): return ' '.join(map(str,ids))
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'splits').mkdir();(root/'data200').mkdir()
            (root/'splits/split_v1.tsv').write_text('clip_id\tside\tcorpus\tgroup_id\na\tdev\tindicvoices\tg1\nb\tdev\tvaani_transcribed\tg2\n')
            (root/'ids').write_text('a\nb\n')
            records=[{'id':i,'duration':.5,'audio':i+'.wav','alignments':{'fast':[{'en':'This is a complete reference sentence.'}]}} for i in ['a','b']]
            for file in ['targets','data200/manifest.jsonl']:
                (root/file).write_text('\n'.join(map(json.dumps,records)))
            identity={'fixture':'tiny-authored'}
            (root/'gate').write_text(json.dumps({'status':'PASS','clips':[{}]*5,'identities':identity,'eos_profiles':[{'eos_id':2}]}))
            adapters=[]
            for index in range(2):
                model=copy.deepcopy(lm);attach(model,rank=2+index,alpha=2)
                with torch.no_grad():
                    for name,param in model.named_parameters():
                        if name.endswith('.b'): param.fill_(.1*(index+1))
                path=root/f'arm{index}.pt';adapters.append(path)
                save(model,path,{'identities':identity,'rank':2+index,'alpha':2,'schedule':'fast','audio_input':'silence'})
            argv=['evaluate','--root',str(root),'--gate',str(root/'gate'),'--ids',str(root/'ids'),
                  '--targets',str(root/'targets'),'--out',str(root/'evaluation.json'),'--device','cpu','--claim-gib','1']
            for path in adapters: argv+=['--adapter',str(path)]
            with patch('sys.argv',argv),patch('tools.mnd_sft.evaluate.identities',return_value=identity),patch('tools.mnd_sft.evaluate.load',return_value=(SimpleNamespace(lm_gen_config={}),None,lm,Tok(),None)),patch('tools.mnd_sft.evaluate.PreparedRows',return_value=Rows([row,row])),patch('tools.mnd_sft.evaluate.user_codes',return_value=user),patch('tools.mnd_sft.evaluate.memory_guard'):
                main()
            result=json.loads((root/'evaluation.json').read_text())
            self.assertEqual(result['status'],'complete')
            self.assertEqual(len(result['arms']),3)
            for arm in result['arms']:
                self.assertEqual(len(arm['rows']),2)
                self.assertEqual([r['group_id'] for r in arm['rows']],['g1','g2'])
                self.assertGreater(arm['nonpad_count'],0)
                self.assertTrue(0<=arm['ending_rate']<=1)
            self.assertNotEqual(result['arms'][0]['nonpad_mean_nll'],result['arms'][1]['nonpad_mean_nll'])


if __name__=='__main__': unittest.main()
