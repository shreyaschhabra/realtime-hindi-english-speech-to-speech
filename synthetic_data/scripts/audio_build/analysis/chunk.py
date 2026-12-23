import csv,json,sys
S='/private/tmp/claude-501/-Users-shreyaschhabra/62a4c7c1-aa9c-43f5-aa0e-151bbde0dae1/scratchpad/'
st=json.load(open(S+'review_state.json')); a=int(sys.argv[1]); b=int(sys.argv[2]); ids=st['todo'][a:b]
B='~/Desktop/luna_haiku_scoring/combined/'
R={r['id']:r for r in csv.DictReader(open('~/Desktop/tts_audio/run5/selection_manifest.csv',encoding='utf-8'))}
rec={}
for l in open(B+'records.jsonl',encoding='utf-8'):
    x=json.loads(l)
    if x['script_id'] in {R[i]['blind_id'] for i in ids}: rec[x['script_id']]=x
for n,i in enumerate(ids,1):
    r=R[i]; x=rec[r['blind_id']]
    print(f"{n}. [{r['gender'][0]}{r['age_band'][-2:]} {r['mode'][:6]}] "+' '.join(s['hi_text'] for s in x['ps_record_stub']['sentences']))
