"""Small fixed set of real examples for inspecting successful and failed routes."""
from official import *
out={}
for l in ['ru','de','nl','ar']:
 X,Y,u,v=trainpair(l,0,1.0);G,L=features(X);H,M=features(Y)
 data=np.load('results/official/'+l+'_1.0.npz')
 assert np.array_equal(u,data['training'][:512]) and np.array_equal(v,data['english'][:512])
 idx={int(j):i for i,j in enumerate(v)}
 yy=[]
 for task,offset in [('massive',0),('intents',18)]:
  labels=label_rows('en',task,'train')
  k={c:j+offset for j,c in enumerate(data[task+'_classes'])}
  yy.append({i:k[labels[i]] for i in v})
 def profile(values):
  return np.round(np.sort(values)[::-1][:12].astype('float64'),5).tolist()
 def pick(i):
  j=idx[int(i)]
  return dict(row=j+1,text=Y[j],profile=profile(H[j]),labels=[d[i] for d in yy])
 rows=[]
 for j in range(24):
  record=dict(text=X[j],profile=profile(G[j]),truth=pick(u[j]))
  for m in ['propagate','consensus']:
   if m+'_ids' in data.files:record[m]=pick(data[m+'_ids'][j])
  rows.append(record)
 out[l]=rows
 print(l,'first 24',[(k,sum(z[k]['row']==z['truth']['row'] for z in rows)) for k in ('propagate','consensus') if k in rows[0]],flush=True)
blob=json.dumps(out,ensure_ascii=False,separators=(',',':'))
assert '</script' not in blob.lower()
Path('demo/samples.json').write_text(blob)
