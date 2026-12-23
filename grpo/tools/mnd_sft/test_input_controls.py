"""Input mutation semantics and a deliberately input-insensitive negative model."""
import unittest
import torch
from .input_controls import corrupt_inputs,evaluate


class InputControls(unittest.TestCase):
    def test_changes_input_not_targets_and_rejects_insensitive_model(self):
        plain=torch.tensor([[[1,2,3,4,5,6]]]);marked=plain.clone();marked[...,3]=9
        variants,end=corrupt_inputs(marked,plain,9)
        self.assertEqual(end,3)
        self.assertTrue(torch.equal(variants['input_end_removed'],plain))
        self.assertEqual(variants['input_end_one_frame_late'].tolist(),[[[1,2,3,4,9,6]]])
        self.assertEqual(variants['input_shift_one_frame'].tolist(),[[[1,1,2,3,9,5]]])
        generated=torch.zeros(1,1,6,dtype=torch.long);original=generated.clone()
        class Model:
            fuser=None;device=torch.device('cpu');delays=[0,0]
            sensitive=True
            def _get_initial_token(self): return torch.zeros(1,2,1,dtype=torch.long)
            def forward_text(self,inputs,*args):
                logits=torch.zeros(1,1,inputs.shape[-1],2)
                if self.sensitive: logits[...,0]=-inputs[:,1:2].float()
                return None,logits
        model=Model()
        self.assertEqual(evaluate(model,generated,marked,plain,9,None,1)['status'],'PASS')
        model.sensitive=False
        self.assertEqual(evaluate(model,generated,marked,plain,9,None,1)['status'],'FAIL')
        self.assertTrue(torch.equal(generated,original))
        self.assertEqual(marked.tolist(),[[[1,2,3,9,5,6]]])
        with self.assertRaises(ValueError): corrupt_inputs(plain,plain,9)
        double=marked.clone();double[...,4]=9
        with self.assertRaises(ValueError): corrupt_inputs(double,plain,9)
