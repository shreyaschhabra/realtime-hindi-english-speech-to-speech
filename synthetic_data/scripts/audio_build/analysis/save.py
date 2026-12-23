import json,sys
a=int(sys.argv[1]); b=int(sys.argv[2]); drops={int(x) for x in sys.argv[3].split(',') if x}
st=json.load(open('review_state.json'))
for n,i in enumerate(st['todo'][a:b],1): st['dec'][i]='drop' if n in drops else 'keep'
json.dump(st,open('review_state.json','w'))
print('decided',len(st['dec']),'| dropped',sum(v=='drop' for v in st['dec'].values()),'| remaining to read',len(st['todo'])-b)
