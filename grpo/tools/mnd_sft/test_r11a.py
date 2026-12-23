import unittest
from .prepare_r11a import carve


class RawPreparation(unittest.TestCase):
    def test_deterministic_group_holdout_excludes_all_training_subsets(self):
        raw={str(i):{'transcript':'text'} for i in range(20)}
        hindi={i:{} for i in raw}
        split=[{'clip_id':i,'side':'train','group_id':'g'+str(int(i)//2)} for i in raw]
        lists,report=carve(raw,hindi,split,holdout_groups=3,smoke_rows=2,pilot_rows=4)
        self.assertEqual((lists,report),carve(raw,hindi,split,holdout_groups=3,smoke_rows=2,pilot_rows=4))
        self.assertEqual(report['actual_holdout_rows'],6)
        groups={r['clip_id']:r['group_id'] for r in split}
        for name in ('train','smoke','pilot'):
            self.assertFalse({groups[i] for i in lists[name]} & {groups[i] for i in lists['heldout_train']})
        raw['external']={'transcript':'unused'}
        _,report=carve(raw,hindi,split,holdout_groups=3,smoke_rows=2,pilot_rows=4)
        self.assertEqual(report['excluded'],{'missing_locked_split':1})
        raw['0']['transcript']=' '
        with self.assertRaises(ValueError): carve(raw,hindi,split,holdout_groups=3,smoke_rows=2,pilot_rows=4)

    def test_proxy_is_rejected_without_fallback(self):
        from .targets import content_schedule
        with self.assertRaisesRegex(ValueError, 'word-anchored'):
            content_schedule({'transcript':'never schedule this','duration':2},{},lambda t:[3], 'proxy-charprop-v0')


class SelectedConversion(unittest.TestCase):
    def fixture(self):
        return ({'id':'a','words':['एक','दो'],'hi_times':[1.,2.],
                 'chunks':[{'en':'one two','hi_end':2}]},
                {'duration':2.5,'hi_words':[{'w':'एक','start':0.,'end':1.},{'w':'दो','start':1.,'end':2.}]})

    def test_exact_word_anchor_and_no_normalization(self):
        from .convert_r11a import convert
        from .targets import content_schedule
        row,manifest=self.fixture();golden=convert(row,manifest)
        frames,report=content_schedule(golden,manifest,lambda t:[4,5], 'r11a')
        self.assertEqual(frames,[(32,4),(33,5)])
        self.assertEqual(report['input_end_marker_frame'],32)
        self.assertFalse(report['last_content_before_input_end'])
        row['words'][0]+=' '
        with self.assertRaisesRegex(ValueError,'word identity'): convert(row,manifest)

    def test_boundary_time_and_drop_denominator(self):
        from .convert_r11a import convert,convert_population
        row,manifest=self.fixture();row['chunks'][-1]['hi_end']=1
        with self.assertRaisesRegex(ValueError,'final Hindi'): convert(row,manifest)
        row,manifest=self.fixture();row['hi_times'][0]=.9
        with self.assertRaisesRegex(ValueError,'time identity'): convert(row,manifest)
        row,manifest=self.fixture();ids=list(map(str,range(10)))
        selected={i:{**row,'id':i} for i in ids};hindi={i:manifest for i in ids}
        del selected['0']
        self.assertTrue(convert_population(selected,hindi,ids)[1]['pass_drop_rule'])
        del selected['1']
        report=convert_population(selected,hindi,ids)[1]
        self.assertFalse(report['pass_drop_rule']);self.assertEqual(report['dropped'],2)
