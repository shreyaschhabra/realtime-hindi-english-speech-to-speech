"""Seeded maximum bipartite matching; all recipients and donors retained."""
from collections import deque
import hashlib
import json
import math
import random


def assign(ids, required, available, seed=1773):
    if len(ids)<2 or len(ids)!=len(set(ids)): raise ValueError('at least two unique IDs required')
    if set(required)!=set(ids) or set(available)!=set(ids): raise ValueError('extent ID coverage differs')
    if any(not isinstance(v,int) or v<=0 for v in [*required.values(),*available.values()]):
        raise ValueError('positive integer extents required')
    rng=random.Random(seed);order=sorted(ids);rng.shuffle(order)
    donors=sorted(ids);rng.shuffle(donors)
    edges={r:[d for d in donors if d!=r and required[d]<=available[r]] for r in order}
    donor_owner={};mapping={}
    for start in order:
        queue=deque([start]);parent={start:None};seen=set();end=None
        while queue and end is None:
            r=queue.popleft()
            for d in edges[r]:
                if d in seen: continue
                seen.add(d)
                if d not in donor_owner: end=(r,d);break
                owner=donor_owner[d]
                if owner not in parent: parent[owner]=(r,d);queue.append(owner)
        if end is None: continue
        r,d=end
        while True:
            mapping[r]=d;donor_owner[d]=r
            if parent[r] is None: break
            r,d=parent[r]
    missing=sorted(set(ids)-set(mapping))
    if missing: raise ValueError(f'no complete constrained derangement: matched={len(mapping)} unmatched={len(missing)} IDs={missing}')
    assert len(set(mapping.values()))==len(ids)
    rows={r:{'donor_id':mapping[r],'required_frames':required[mapping[r]],'available_frames':available[r]} for r in sorted(ids)}
    receipt={'policy':'length-constrained-bipartite-derangement-v1','seed':seed,'rows':rows,
             'uniform_random_derangement':False}
    receipt['sha256']=hashlib.sha256(json.dumps(receipt,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return mapping,receipt


def prepare(ids,golden,manifest,tok,profile,delays,schedule,seed=1773):
    from .targets import content_schedule,text_stream,schedule_encoder
    required={}
    for clip in ids:
        frames,_=content_schedule(golden[clip],manifest[clip],schedule_encoder(tok),schedule)
        required[clip]=len(text_stream(frames,tok.pad_id(),profile))+delays[0]+max(delays)+1
    available={c:math.ceil((manifest[c]['duration']+10)*12.5) for c in ids}
    return assign(ids,required,available,seed)
