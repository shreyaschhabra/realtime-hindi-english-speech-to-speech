"""CPU identity selection for numerical replay, independent of model imports."""
WORST_TWO=('agriculture_livestock-006-03','agriculture_livestock-006-05-alt')


def select_ids(pilot_path, count, explicit=None):
    ids=list(explicit) if explicit is not None else pilot_path.read_text().splitlines()[:count]
    if count<1 or len(ids)!=count or len(set(ids))!=count:
        raise ValueError('need requested distinct replay IDs')
    if any(not isinstance(i,str) or not i or i!=i.strip() or '/' in i or '\\' in i or i in ('.','..') for i in ids):
        raise ValueError('invalid replay clip ID')
    return ids
