import unittest
from .aligned import convert_aligned,content_schedule,normalize,surface_words

class Aligned(unittest.TestCase):
    def fixture(self):
        row={'id':'a','words':['हां','जी'],'hi_times':[1.,2.], 'chunks':[{'hi_end':1,'en':'Hello, world!'},{'hi_end':2,'en':'Yes.'}]}
        manifest={'duration':4.,'hi_words':[{'w':'हां','start':0.,'end':1.},{'w':'जी','start':1.,'end':2.}]}
        timestamp={'id':'a','duration':2.,'words':[{'word':'hello','start':0.,'end':.3},{'word':'world','start':.5,'end':.9},{'word':'yes','start':1.,'end':1.3}]}
        return row,manifest,timestamp
    def test_real_offsets_serialization_and_no_truncation(self):
        row,m,w=self.fixture();target=convert_aligned(row,m,w)
        frames,stats=content_schedule(target,m,lambda text:list(range(20)))
        self.assertEqual(frames[0][0],19)
        self.assertEqual(len(frames),60)
        self.assertTrue(all(b[0]>a[0] for a,b in zip(frames,frames[1:])))
        self.assertGreater(stats['serialized_collision_tokens'],0)
        self.assertGreater(stats['overflow_after_input_marker_frames'],0)
        self.assertEqual(stats['token_before_hindi_sync'],0)
    def test_normalized_identity_and_bad_inputs(self):
        row,m,w=self.fixture()
        self.assertIn('aligned-v0',convert_aligned(row,m,w)['alignments'])
        for mutate in (lambda w:w['words'].pop(),lambda w:w['words'][0].update(word='other'),lambda w:w['words'][0].update(start=float('nan')),lambda w:w.update(id='b')):
            row,m,w=self.fixture();mutate(w)
            with self.assertRaises(ValueError): convert_aligned(row,m,w)
    def test_readiness_delays_next_chunk(self):
        row,m,w=self.fixture();target=convert_aligned(row,m,w)
        frames,_=content_schedule(target,m,lambda text:[1])
        self.assertEqual([f for f,_ in frames],[19,25,32])

    def test_punctuation_only_tokens_leave_no_whitespace_identity(self):
        self.assertEqual([normalize(w) for w in surface_words('“ Hello , world !')],['hello','world'])
