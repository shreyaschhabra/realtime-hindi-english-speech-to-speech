"""Explicit population validation; no model/runtime dependencies."""
import csv


def unique_ids(path):
    ids=path.read_text().splitlines()
    if not ids or any(not i.strip() or i!=i.strip() for i in ids) or len(ids)!=len(set(ids)):
        raise ValueError('nonempty unique unpadded population IDs required')
    return ids


def group_disjoint(left,right,split):
    with split.open() as stream: rows=list(csv.DictReader(stream,delimiter='\t'))
    indexed={r['clip_id']:r for r in rows}
    if len(indexed)!=len(rows): raise ValueError('duplicate locked split ID')
    for clip in set(left)|set(right):
        row=indexed.get(clip,{})
        if row.get('side')!='train' or not row.get('group_id'):
            raise ValueError('population member is not grouped locked train: '+clip)
    unsafe={r['group_id'] for r in rows if r['side']!='train'}
    l={indexed[i]['group_id'] for i in left};r={indexed[i]['group_id'] for i in right}
    if l&r or set(left)&set(right): raise ValueError('training/heldout group overlap')
    if (l|r)&unsafe: raise ValueError('population group also appears outside locked train')


def heldout_train(ids_path,training_paths,split):
    if not training_paths: raise ValueError('all optimizer population lists required')
    ids=unique_ids(ids_path)
    train=set()
    for path in training_paths: train.update(unique_ids(path))
    group_disjoint(ids,train,split)
    return ids


def adapter_population_identity(metadata, training_hashes, heldout_hash):
    """Require a saved adapter to attest to declared training and exclusions."""
    if not metadata.get('list_sha256') or metadata['list_sha256'] not in training_hashes:
        raise ValueError('adapter optimizer population not declared')
    if not heldout_hash or heldout_hash not in metadata.get('exclusion_sha256',{}).values():
        raise ValueError('adapter lacks frozen heldout exclusion identity')
