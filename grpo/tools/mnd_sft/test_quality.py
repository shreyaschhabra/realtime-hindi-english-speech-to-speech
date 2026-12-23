import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from .quality import chrf,measurements,screen
from .safety import disk_guard


class Quality(unittest.TestCase):
    def test_metric_and_damage_checks(self):
        text='The first sentence ends. These are the final reference words.'
        self.assertEqual(chrf(text,text),100.)
        self.assertEqual(chrf('',text),0.)
        values=measurements(text,[['The first sentence ends.','These are the final reference words.']])
        self.assertEqual(values['retention'],1.)
        base={str(i):{**values,'group_id':str(i),'first_content_minus_input_end_s':-2.,'last_content_minus_input_end_s':0.} for i in range(3)}
        self.assertTrue(screen(base,base)['pass'])
        for field,value,check in [('retention',.6,'retention_mean'),('retention',.7,'retention_net_tail'),
                                 ('chrf',90.,'chrf_damage'),('length_ratio',2.,'length_outside_share'),
                                 ('repeated_trigram_excess_rate',.1,'repeated_trigrams'),
                                 ('first_content_minus_input_end_s',-3.1,'median_first_shift'),
                                 ('last_content_minus_input_end_s',.51,'median_last_shift')]:
            changed=copy.deepcopy(base)
            for row in changed.values(): row[field]=value
            result=screen(base,changed)
            self.assertFalse(result['checks'][check],check)
        changed=copy.deepcopy(base);changed['0'].pop('retention')
        with self.assertRaises(ValueError): screen(base,changed)
        with tempfile.TemporaryDirectory() as folder:
            with patch('tools.mnd_sft.safety.shutil.disk_usage',return_value=SimpleNamespace(free=14_999_999_999)):
                with self.assertRaises(ValueError): disk_guard(Path(folder))
