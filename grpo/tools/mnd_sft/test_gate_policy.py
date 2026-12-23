import copy
import unittest
from .gate_policy import POLICY,numerical,completed
from .replay_ids import WORST_TWO


def receipt():
    text={'status':'PASS','max_abs_logp_delta':.02,'nonfinite':0}
    control={'detected':True,'comparison':{'max_abs_logp_delta':.6}}
    return {'policy':POLICY,'dtype':'float32','atol':.05,'tf32':False,'status':'PASS',
            'identities':{'fixture':'authored'},'eos_profiles':[{'eos_id':2}],'controls_status':'PASS',
            'clips':[{'clip_id':clip,'input_reconstruction_exact':True,'text_raw':copy.deepcopy(text),
                      'text_pad2':copy.deepcopy(text),'precision':{'weights':'float32','streaming_hidden':'torch.float32','autocast':False},
                      'live_repeat_control':{'generated_token_disagreements':0,'inputs_exact':True,'text':{'status':'PASS'}},
                      'input_alignment_controls':{'status':'PASS','controls':{key:copy.deepcopy(control) for key in
                          ('input_end_removed','input_end_one_frame_late','input_shift_one_frame')}}} for clip in WORST_TWO]}


class GatePolicy(unittest.TestCase):
    def test_missing_bad_nonfinite_or_wrong_clip_rejected(self):
        completed(receipt())
        changes=[lambda g:g['clips'].reverse(),lambda g:g.update(dtype='bfloat16'),
                 lambda g:g['clips'][1]['text_raw'].update(max_abs_logp_delta=float('nan')),
                 lambda g:g['clips'][1]['text_pad2'].update(max_abs_logp_delta=.050001),
                 lambda g:g['clips'][1]['precision'].update(streaming_hidden='torch.bfloat16'),
                 lambda g:g['clips'][0].update(input_reconstruction_exact=False)]
        for change in changes:
            g=receipt();change(g)
            with self.assertRaises(ValueError): numerical(g)
        for delta in (.5,float('inf'),float('nan')):
            g=receipt();g['clips'][1]['input_alignment_controls']['controls']['input_end_removed']['comparison']['max_abs_logp_delta']=delta
            with self.assertRaises(ValueError): completed(g)
        g=receipt();g['controls_status']='NOT_RUN'
        numerical(g)
        with self.assertRaises(ValueError): completed(g)
