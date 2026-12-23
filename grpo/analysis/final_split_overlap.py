import json, collections, sys
import pyarrow.parquet as pq
t = pq.read_table('final_200h.parquet')
print('columns', t.column_names, 'rows', t.num_rows)
keep_cols = [c for c in t.column_names if c.lower() in ('id', 'split', 'side', 'duration', 'duration_s', 'source')]
d = t.select(keep_cols).to_pydict()
S = json.load(open('sets.json'))
fid = d['id']; side = dict(zip(fid, d.get('split') or d.get('side') or ['?'] * len(fid)))
fdur = dict(zip(fid, d.get('duration') or d.get('duration_s') or [0] * len(fid)))
print('sample id', fid[0], '| split', collections.Counter(side.values()), '| hours %.2f' % (sum(fdur.values()) / 3600))
dur = {**{i: float(v) for i, v in fdur.items()}, **{k: v for k, v in S['dur'].items() if v}}
h = lambda s: sum(dur.get(i, 0) for i in s) / 3600
sets = {n: set(S[k]) for n, k in (('SFT75 train file', 'sft75'), ('SFT_FULL round-2', 'r2'), ('GRPO prompt file', 'grpo'))}
sets['UNION'] = set().union(*sets.values())
L = {k: set(S[k]) for k in ('heldout', 'bench_conflict', 'devtest_conflict', 'drop', 'keep', 'new', 'non682', 'dev')}
print('nontrainable-682 marked final heldout:', len(L['non682'] & L['heldout']))
for name, s in sets.items():
    inside = s & set(fid)
    print(f"\n== {name}: {len(s)} clips {h(s):.2f} h")
    print(f"  in final 200 h: {len(inside)} ({h(inside):.2f} h) by split {dict(collections.Counter(side[i] for i in inside))}")
    print(f"  NOT in final 200 h: {len(s - inside)} ({h(s - inside):.2f} h)")
    for n in ('heldout', 'bench_conflict', 'devtest_conflict', 'drop'):
        x = s & L[n]
        print(f"  on {n} list: {len(x)} ({h(x):.2f} h)" + (f", of these in nontrainable-682: {len(x & L['non682'])}" if x else ''))
print('\ndev401 on devtest_conflict:', len(L['dev'] & L['devtest_conflict']), '| in final train:', sum(side.get(i) == 'train' for i in L['dev']), '| heldout list:', len(L['dev'] & L['heldout']))
u = sets['UNION']
print('\nunion + dev401:', len(u & L['dev']))
