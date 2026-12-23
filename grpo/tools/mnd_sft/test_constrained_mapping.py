import itertools
import unittest
from .constrained_mapping import assign
from .safety import noise_loss_guard

class ConstrainedTests(unittest.TestCase):
    def test_mapping_and_seed_and_impossible(self):
        ids=list('abcd');req=dict(zip(ids,[1,2,3,4]));cap=dict.fromkeys(ids,4)
        m,r=assign(ids,req,cap)
        self.assertEqual(set(m.values()),set(ids));self.assertTrue(all(k!=v for k,v in m.items()))
        self.assertEqual((m,r),assign(ids[::-1],req,cap))
        with self.assertRaisesRegex(ValueError,'unmatched='): assign(ids,req,dict.fromkeys(ids,1))

    def test_matching_against_exhaustive_feasibility(self):
        ids=list('abc')
        for needs in itertools.product(range(1,4),repeat=3):
            for limits in itertools.product(range(1,4),repeat=3):
                feasible=any(all(r!=d and needs[ids.index(d)]<=limits[i] for i,(r,d) in enumerate(zip(ids,perm))) for perm in itertools.permutations(ids))
                try: m,_=assign(ids,dict(zip(ids,needs)),dict(zip(ids,limits)))
                except ValueError:
                    self.assertFalse(feasible);continue
                self.assertTrue(feasible)
                self.assertTrue(all(k!=v and needs[ids.index(v)]<=limits[ids.index(k)] for k,v in m.items()))

    def test_noise_guard(self):
        self.assertEqual(noise_loss_guard([1.]*19,20)['status'],'CALIBRATING')
        self.assertEqual(noise_loss_guard([1.]*39,20)['status'],'WAITING_DISJOINT_WINDOW')
        self.assertEqual(noise_loss_guard([1.]*40,20)['status'],'PASS')
        noise=[.9,1.1]*10
        noise_loss_guard(noise+noise,20)
        with self.assertRaisesRegex(ValueError,'sustained'): noise_loss_guard(noise+[2.]*20,20)
        for value in [float('nan'),float('inf')]:
            with self.assertRaises(ValueError): noise_loss_guard([value],20)
        # New history is sufficient state, including after exact resume.
        self.assertEqual(noise_loss_guard(noise+noise,20),noise_loss_guard((noise+noise)[:],20))
