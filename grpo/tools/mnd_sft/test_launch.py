"""Mocked full-card policy; no nvidia-smi or GPU required."""
import json
from pathlib import Path
import tempfile
import unittest
from .launch import wait_for_card, check_gate


class LaunchTests(unittest.TestCase):
    def test_refuse_holders_even_with_free_memory(self):
        state={'total_gib':80,'free_gib':79,'holders':[{'pid':123,'user':'other'}]}
        with self.assertRaises(ValueError): wait_for_card(70,snapshot=lambda:state)

    def test_consecutive_reset_and_claim(self):
        states=iter([79,79,60,79,79,79]); checks=[]
        def snapshot():
            free=next(states);checks.append(free)
            return {'total_gib':80,'free_gib':free,'holders':[]}
        wait_for_card(79,wait=True,consecutive=3,snapshot=snapshot,sleep=lambda _:None)
        self.assertEqual(len(checks),6)
        with self.assertRaises(ValueError):
            wait_for_card(81,snapshot=lambda:{'total_gib':80,'free_gib':79,'holders':[]})

    def test_gate_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'gate.json'
            for receipt in ({'status':'FAIL'},{'status':'PASS','clips':[{}]*2,'diagnostic_only':True}):
                path.write_text(json.dumps(receipt))
                with self.assertRaises(ValueError): check_gate(path)
