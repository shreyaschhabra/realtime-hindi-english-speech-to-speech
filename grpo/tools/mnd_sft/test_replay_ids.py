"""Explicit worst-clip selection must not silently revert to pilot prefix."""
from pathlib import Path
import tempfile
import unittest
from .replay_ids import select_ids,WORST_TWO


class ReplayIds(unittest.TestCase):
    def test_explicit_does_not_depend_on_pilot_membership(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'absent-pilot'
            self.assertEqual(select_ids(path,2,WORST_TWO),list(WORST_TWO))
            for ids in [(WORST_TWO[0],)*2,(WORST_TWO[0],),('../escape',WORST_TWO[0])]:
                with self.assertRaises(ValueError): select_ids(path,2,ids)
            path.write_text('other1\nother2\nother3\n')
            self.assertEqual(select_ids(path,2),['other1','other2'])
            self.assertEqual(select_ids(path,2,WORST_TWO),list(WORST_TWO))
