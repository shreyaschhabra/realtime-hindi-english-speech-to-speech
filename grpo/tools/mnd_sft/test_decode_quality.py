"""Authored input/identity and empty-output quality regressions; no real checkpoint."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from .decode_quality import validate_inputs,references,verify_adapter,verify_gate
from .quality import measurements,screen
from .runtime import digest

class DecodeQuality(unittest.TestCase):
    def test_frozen401_references_and_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'splits').mkdir();(root/'data200').mkdir()
            rows=[{'clip_id':str(i),'side':'dev','corpus':'indicvoices','group_id':'g'+str(i)} for i in range(401)]
            header='clip_id\tside\tcorpus\tgroup_id\n'
            text=header+''.join('\t'.join(r.values())+'\n' for r in rows)
            for name in ('split_v1.tsv','codex_dev_real_v1.tsv'): (root/'splits'/name).write_text(text)
            ids=root/'ids';ids.write_text(''.join(str(i)+'\n' for i in range(401)))
            manifest=[]
            for i in range(401):
                (root/'data200'/str(i)).touch();manifest.append({'id':str(i),'duration':1.,'audio':str(i)})
            (root/'data200/manifest.jsonl').write_text('\n'.join(map(json.dumps,manifest)))
            refs=[root/'luna',root/'grok']
            for path in refs:path.write_text('\n'.join(json.dumps({'clip_id':str(i),'en_sents':['These are the reference final words.']}) for i in range(401)))
            self.assertEqual(len(validate_inputs(root,ids,refs)[0]),401)
            with self.assertRaises(ValueError): references([refs[0],refs[0]],['0'])
            (root/'data200/0').unlink()
            with self.assertRaises(ValueError):validate_inputs(root,ids,refs)
            ids.write_text('0\n')
            with self.assertRaises(ValueError):validate_inputs(root,ids,refs)

    def test_original_source_and_adapter_attestation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'tools/mnd_sft').mkdir(parents=True);(root/'splits').mkdir()
            sources={'runtime.py':digest(Path(__file__).with_name('runtime.py'))}
            (root/'tools/mnd_sft/runtime.py').write_bytes(Path(__file__).with_name('runtime.py').read_bytes())
            gate={'source_hashes':sources};path=root/'gate';path.write_text(json.dumps(gate))
            with patch('tools.mnd_sft.decode_quality.completed'):
                verify_gate(path,root)
                (root/'tools/mnd_sft/runtime.py').write_text('changed')
                with self.assertRaises(ValueError):verify_gate(path,root)
            ids=root/'ids';ids.write_text('a\n')
            (root/'splits/split_v1.tsv').write_text('clip_id\tside\tgroup_id\na\ttrain\tg1\n')
            a=SimpleNamespace(training_ids=ids,gate=path,root=root,schedule='r11a',audio_input='silence')
            saved={'format':'mnd-temporal-lora-v1','metadata':{'identities':{},'shuffled_targets':False,'schedule':'r11a','audio_input':'silence','list_sha256':digest(ids),'gate_sha256':digest(path),'source_sha256':sources,'split_sha256':digest(root/'splits/split_v1.tsv')}}
            verify_adapter(saved,a,gate,{})
            saved['metadata']['shuffled_targets']=True
            with self.assertRaises(ValueError):verify_adapter(saved,a,gate,{})

    def test_empty_offsets_excluded_and_group_pairing(self):
        value=measurements('',[['These are the final reference words.']]*2)
        self.assertEqual(value['retention'],0.);self.assertTrue(value['length_outside'])
        base={str(i):{**value,'group_id':str(i),'empty':True,'first_content_minus_input_end_s':None,'last_content_minus_input_end_s':None} for i in range(3)}
        result=screen(base,base)
        self.assertEqual(result['offset_pairs'],0);self.assertEqual(result['offset_pairs_excluded_empty'],3)
        self.assertFalse(result['pass'])
        other=copy.deepcopy(base);other['0']['group_id']='different'
        with self.assertRaises(ValueError):screen(base,other)
