"""One-file offline probe of the final E5 residual, frozen kernel and a new blind order."""
from pathlib import Path
import base64,csv,hashlib,json,sys
HERE=Path('Jdemo')
DATA=Path('data/compact_demo.json')
WORKER=Path('data/compact_worker.cjs')
METHODS=('full','skip','project','teacher','plane100','orth0')
def b64(buf):return base64.b64encode(buf).decode()
def read(ref):
 import numpy as np
 with np.load(Path('results')/(ref+'.npz')) as f:return dict(f)
def prepare():
 import numpy as np
 from scipy.special import ndtr,ndtri
 from channel_perturb import setup,outputs,load_weights,Tokenizer,ROOT,HASH,digest,raw,branches,train_head,classify
 model=load_weights();a=setup();del a['residual']
 assert digest(ROOT/'tokenizer.json')==HASH['tokenizer.json']
 tok=Tokenizer.from_file(str(ROOT/'tokenizer.json'));tok.no_padding();tok.no_truncation()
 W,classes=train_head();assert len(classes[1])==60
 with np.load('../data/e5/massive_e5.npz') as z:X=z['en_dose']
 assert X.shape==(1536,384) and W.shape==(1536,78)
 V=a['directions'];U=np.random.default_rng(633305).standard_normal((384,2))
 U-=U.mean(0);U-=V@(V.T@U);U=np.linalg.qr(U)[0]
 b=a['center'];h=a['W']@b+a['b'];bias=(a['V']@(h*ndtr(h))+a['c'])@V
 T=read('channel_compact/teacher')
 def f32(x):return b64(x.astype('<f4').tobytes())
 def flat(x):return x.ravel().tolist()
 data=dict(normal=ndtri(np.arange(1,768)/768).tolist(),wasm=b64((HERE/'engine.wasm').read_bytes()),
           source=b64(read('channel_synthetic/uniform12')['f16'].tobytes()),X=f32(X),W=f32(W[:,18:]),
           V=flat(V),U=flat(U),bias=flat(bias),gamma=flat(a['gamma']),beta=flat(a['beta']),
           teacher={k:flat(T[k]) for k in ('L','H','offset')},classes=classes[1],target={},metrics={},queries=[],audit={})
 i,j=np.tril_indices(384)
 rows=list(csv.DictReader(Path('results/channel_perturb_tasks.csv').open()))
 for m in METHODS:
  z=read('channel_perturb/cal_'+m)
  p=z['p_3'];inv=np.argsort(p)
  H=np.zeros((384,384),dtype='<u2')
  H[i,j]=H[j,i]=z['f16_3'].view('<u2')
  canonical=H[np.ix_(inv,inv)]
  assert np.array_equal(canonical[np.ix_(p,p)],H)
  data['target'][m]=b64(canonical[i,j].tobytes())
  q=read('channel_perturb/map_'+m+'_3')
  data['metrics'][m]=dict(hits=int((p[q['map_moment3']]==np.arange(384)).sum()))
  for lang in ('en','ko'):
   for tag,method,index in [('direct','direct','-1'),('mapped','moment3','3')]:
    r=next(r for r in rows if r['edit']==m and r['language']==lang and r['block']==index and r['method']==method and r['task']=='intent' and r['subset']=='all')
    data['metrics'][m][lang+'_'+tag]=int(r['correct'])
  data['audit'][m]=dict(perm=p.tolist(),order=q['map_moment3'].tolist(),sha=hashlib.sha256(z['f16_3'].tobytes()).hexdigest())
 en=raw('massive','en','test')
 for l in ('en','ko'):
  allq=raw('massive',l,'test')
  ids=list(allq)[:8]
  earlier=read('channel_perturb/queries_'+l)
  assert np.array_equal(earlier['ids'][:8],ids)
  order,lens,R,F=branches(model,tok,[allq[q]['text'] for q in ids]);inv=np.argsort(order)
  first=np.r_[0,np.cumsum(lens)];items=[]
  for t,k in enumerate(ids):
   s=slice(first[inv[t]],first[inv[t]+1])
   items.append(dict(language=l,id=k,text=allq[k]['text'],english=en[k]['text'],R=f32(R[s]),F=f32(F[s]),gold=int(earlier['gold'][1,t]),audit={}))
  # Recompute exactly these 8 rows through the original formula without writing
  # diagnostic kernel files intended only for the full calibration experiments.
  from compact_similarity import changes
  for e,x in changes(a,R,F,lens,inv):
   if e not in METHODS:continue
   answers=classify(x,X,W)
   assert np.array_equal(answers[1],earlier['direct_'+e][1,:8]),(l,e)
   for t,k in enumerate(ids):
    items[t]['audit'][e]=dict(embedding=f32(x[t]),answer=int(answers[1,t]),mapped=int(earlier[e+'_3_moment3'][1,t]))
  data['queries'].extend(items)
 DATA.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')))
 print('Queries in demo',len(data['queries']),'temporary size',DATA.stat().st_size)
def source():
 source=(HERE/'engine.js').read_text().split('function bottomVectors')[0]
 source+=(HERE/'subspace.js').read_text()+'\n'+(HERE/'transport_worker.js').read_text()
 WORKER.write_text(source)
 return source
def render():
 worker=source()
 template=(HERE/'compact.template').read_text()
 obj=json.loads(DATA.read_text());del obj['audit']
 for q in obj['queries']:del q['audit']
 data=json.dumps(obj,ensure_ascii=False,separators=(',',':'))
 labels=Path('demo/ui.js').read_text().split('const EX=')[0]
 for k,code in dict(DATA=data,ENGINE=json.dumps(worker,ensure_ascii=False),OPERATIONS=(HERE/'random_ops.js').read_text(),ACTIVATE=(HERE/'compact_ops.js').read_text(),LABELS=labels,UI=(HERE/'compact_ui.js').read_text()).items():
  key='__'+k+'__'
  assert template.count(key)==1 and '</script' not in code.lower()
  template=template.replace(key,code)
 dst=HERE/'compact.html'
 assert len(template.encode())<12_000_000 and '"audit":' not in template
 dst.write_text(template)
 print('Standalone file',dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
 flags=sys.argv[1:] or ['prepare','render']
 if 'prepare' in flags:prepare()
 if 'source' in flags:source()
 if 'render' in flags:render()
