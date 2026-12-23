import tempfile
import unittest
from pathlib import Path
from .populations import heldout_train


class PopulationTests(unittest.TestCase):
    def test_rejects_cross_group_leakage_and_unsafe_split_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);split=root/'split.tsv';ids=root/'dev.txt';train=root/'train.txt'
            split.write_text('clip_id\tside\tgroup_id\na\ttrain\tg1\nb\ttrain\tg2\nc\ttrain\tg1\nd\tdev\tg3\ne\ttrain\tg3\n')
            ids.write_text('a\n');train.write_text('b\n')
            self.assertEqual(heldout_train(ids,[train],split),['a'])
            for invalid in ('c\n','e\n','a\n','missing\n','b\nb\n'):
                train.write_text(invalid)
                with self.assertRaises(ValueError): heldout_train(ids,[train],split)
            with self.assertRaises(ValueError): heldout_train(ids,[],split)

    def test_saved_adapter_requires_matching_training_and_exclusion_hashes(self):
        from .populations import adapter_population_identity
        correct={'list_sha256':'train-sha','exclusion_sha256':{'heldout.txt':'holdout-sha'}}
        adapter_population_identity(correct,['train-sha','smoke-sha'],'holdout-sha')
        for meta,train,heldout in [({},['train-sha'],'holdout-sha'),
                (correct,['other-train'],'holdout-sha'),(correct,['train-sha'],'other-heldout'),
                ({'list_sha256':'train-sha'},['train-sha'],'holdout-sha'),
                ({'list_sha256':None,'exclusion_sha256':{}},[None],None)]:
            with self.assertRaises(ValueError): adapter_population_identity(meta,train,heldout)
