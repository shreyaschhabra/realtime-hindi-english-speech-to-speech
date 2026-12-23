import json, collections
import pyarrow.parquet as pq
S = json.load(open('sets.json'))
f = pq.read_table('final_200h.parquet', columns=['id', 'split', 'in_track_a', 'duration_s', 'audio_sha256']).to_pydict()
side = dict(zip(f['id'], f['split'])); ta = dict(zip(f['id'], f['in_track_a'])); dur = dict(zip(f['id'], f['duration_s']))
c = pq.read_table('clip_split_v1.parquet'); print('clip_split columns', c.column_names)
c = c.to_pydict(); idc = 'id' if 'id' in c else list(c)[0]
rows = {i: {k: c[k][n] for k in c} for n, i in enumerate(c[idc])}
union = set(S['sft75']) | set(S['r2']) | set(S['grpo'])
bench = set(S['bench_conflict']); trained_bench = union & bench
print('trained on bench_conflict:', len(trained_bench), 'of', len(bench))
print('  their clip_split_v1 (split, is_bench, in_nontrain_list):', collections.Counter((rows[i].get('split'), rows[i].get('is_bench'), rows[i].get('in_nontrain_list')) if i in rows else 'not in clip_split' for i in trained_bench).most_common(6))
allbench = {i for i, r in rows.items() if str(r.get('is_bench')) == '1'}
print('clip_split is_bench ids:', len(allbench), '| trained on:', len(union & allbench), '(sft75', len(set(S['sft75']) & allbench), ', r2', len(set(S['r2']) & allbench), ', grpo', len(set(S['grpo']) & allbench), ')')
nt = {i for i, r in rows.items() if str(r.get('in_nontrain_list')) == '1'}
print('clip_split in_nontrain_list ids:', len(nt), '| trained on:', len(union & nt), '| dev401 on it:', len(set(S['dev']) & nt))
print('final in_track_a values', collections.Counter(f['in_track_a']), '| union ids flagged in_track_a true:', sum(1 for i in union if ta.get(i)), '| in_track_a ids not in our union:', sum(1 for i, v in ta.items() if v and i not in union))
dev = set(S['dev'])
clean_excl = set(S['devtest_conflict']) | set(S['heldout']) | set(S['bench_conflict']) | set(S['drop'])
leak = {i for i in dev if side.get(i) == 'train' and i not in clean_excl}
print('dev401 marked train in final AND on no exclude list (would be trained by a Track B SFT):', len(leak), 'of 401')
