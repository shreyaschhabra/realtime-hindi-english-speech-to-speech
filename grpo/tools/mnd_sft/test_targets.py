import unittest
from .targets import content_schedule,text_stream,eos_observation
from .audit_targets import audit


class TargetsTest(unittest.TestCase):
    def setUp(self):
        self.m={'hi_words':[{'w':'a','start':0.,'end':.1},{'w':'b','start':.1,'end':.11}], 'source':{'corpus':'fixture'}}
        self.g={'hindi':{'words':['a','b']},'alignments':{'fast':[{'after_word':1,'en':'a b c'},{'after_word':2,'en':'d e'}]}}
        self.encode=lambda s:[10+i for i,_ in enumerate(s.split())]

    def test_ceil_and_collision_no_drop(self):
        frames,metrics=content_schedule(self.g,self.m,self.encode)
        self.assertEqual(frames,[(8,10),(9,11),(10,12),(11,10),(12,11)])
        self.assertGreaterEqual(metrics['first_token_s'],.6)
        profile=eos_observation([3,10,11,3,2],3,2,'fixture')
        self.assertEqual(text_stream(frames,3,profile)[-1],2)
        self.assertEqual(len(text_stream(frames,3,profile)),15)

    def test_blank_chunk_rejected_before_tokenizer(self):
        import copy
        from unittest.mock import Mock
        for blank in ('',' ','\t\n','\u2003',None):
            with self.subTest(blank=blank):
                golden=copy.deepcopy(self.g)
                golden['alignments']['fast'][0]['en']=blank
                encode=Mock(return_value=[10])
                with self.assertRaisesRegex(ValueError,'blank English alignment chunk'):
                    content_schedule(golden,self.m,encode)
                encode.assert_not_called()
                result=audit({'x':golden},{'x':self.m},['x'],encode)
                self.assertEqual(result['failed'],1)
                self.assertEqual(result['failure_reasons'],{'blank English alignment chunk':1})

    def test_fail_closed_words_and_eos(self):
        self.g['hindi']['words'][0]='wrong'
        result=audit({'x':self.g},{'x':self.m},['x'],self.encode)
        self.assertEqual(result['failed'],1)
        self.assertEqual(result['failure_corpus_mix'],{'fixture':1})
        with self.assertRaises(ValueError):
            text_stream([(3,10)],3,{})


if __name__=='__main__':
    unittest.main()
