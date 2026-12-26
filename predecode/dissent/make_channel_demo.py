"""Reproduce the two-language offline demonstration and its payload."""
import sys,json
D=384
from pathlib import Path
import base64,csv,hashlib
HERE=Path('Jdemo')
DATA=Path('data/channels.json')
CHOSEN=('ru','ko')
EXAMPLES=(0,4,9,11,30,50,400,1100,1500,1890,2113,2368)
def b64(a):
 import numpy as np
 return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
def enc(a):
 import numpy as np
 assert a.dtype==np.dtype('float32');return b64(a)
def lower(A):
 import numpy as np
 assert A.shape==(D,D) and np.allclose(A,A.T,atol=2e-6)
 return enc(A[np.tril_indices(D)])
def payload():
 import numpy as np
 from scipy.special import ndtri
 from channels import train_head,c,TASKS,CONDITIONS,matching_inputs,read
 W,cls=train_head()
 assert W.shape==(1536,78)
 h=np.load('results/official/ru_1.0.npz')
 assert cls==[list(h[t+'_classes']) for t in TASKS]
 with np.load('../data/e5/massive_e5.npz') as raw:
  X=raw['en_dose']
  obj=dict(K=lower(c.corr(X)),Xt=enc(X.T),W=enc(np.pad(W,[(0,0),(0,2)])),normal=ndtri(np.arange(1,768)/768).tolist(),labels=cls,languages={})
  for l in CHOSEN:
   Z=raw[l+'_test']
   with np.load('results/channels/'+l+'_full.npz') as z:
    T=read('intents',l,'test')
    assert np.array_equal(np.array([int(t['id']) for t in T]),z['test'])
    samples=[dict(i=k,id=int(T[k]['id']),text=T[k]['text']) for k in EXAMPLES]
    for e in samples:assert T[e['i']]['label']==cls[1][z['gold'][1,e['i']]]
    info=dict(T=enc(Z),gold=b64(z['gold'].astype('uint8')),orig=b64(z['original'].astype('uint8')),samples=samples,H={},sizes={},base_perm=z['permutation'].tolist())
    info['base_maps']={m:z['map_'+m].tolist() for m in ['raw','coarse','mid','fine']}
    with np.load(f'results/channel_swap/{l}_small.npz') as trial,np.load(f'results/channel_null/{l}_small.npz') as spectral:
     assert np.array_equal(trial['permutation'],z['permutation']) and np.array_equal(spectral['permutation'],z['permutation'])
     for key,m in [('second','second'),('exchange','target_exchange'),('recover','bottom3_exchange')]:
      info['base_maps']['small_'+key]=trial['map_'+m].tolist()
     info['base_maps']['small_weak2']=spectral['map_bottom2'].tolist()
   for cond in CONDITIONS:
    _,U,ids,cal,perm,meta=matching_inputs(raw,l,cond)
    info['sizes'][cond]=len(U)
    # Undo the fixed laboratory permutation. At runtime a fresh random
    # permutation is applied before sending the graph to the worker.
    info['H'][cond]=lower(c.corr(U[:,np.argsort(perm)].copy()))
   obj['languages'][l]=info
 obj['wasm']=base64.b64encode((HERE/'engine.wasm').read_bytes()).decode()
 DATA.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':')))
 print('data',DATA.stat().st_size,hashlib.sha256(DATA.read_bytes()).hexdigest(),flush=True)
def measurements():
 with open('results/channel_summary.csv') as f:rows=list(csv.DictReader(f))
 out={}
 for r in rows:
  if int(r['languages'])!=16:continue
  cond,method,task=(r[k] for k in ('condition','method','task'))
  block=out.setdefault(cond,{}).setdefault(method,dict(ch=int(r['correct_channels']),perfect=int(r['perfect_languages'])))
  block[task]=[int(r['correct']),int(r['equal_original'])]
 with open('results/channel_spectral_rows.csv') as f:raw=list(csv.DictReader(f))
 for tag,m in [('second','second'),('exchange','target_exchange'),('recover','bottom3_exchange'),('weak2','bottom2')]:
  for task in ('massive','intents'):
   group=[r for r in raw if r['condition']=='small' and r['task']==task and r['method']==m]
   assert len(group)==16
   block=out['small'].setdefault(tag,dict(ch=sum(int(r['hits']) for r in group),perfect=sum(int(r['hits'])==384 for r in group)))
   block[task]=[sum(int(r['correct']) for r in group),sum(int(r['same']) for r in group)]
 return out
def render():
 ui=(HERE/'index.template').read_text()
 labels=Path('demo/ui.js').read_text().split('const EX=')[0]
 code=(HERE/'engine.js').read_text()
 payload=json.loads(DATA.read_text())
 for info in payload["languages"].values():
  for key in ("base_perm","base_maps"):del info[key]
 parts=dict(DATA=json.dumps(payload,ensure_ascii=False,separators=(",",":")),LABELS=labels,WORKER=json.dumps(code,ensure_ascii=False),SUMMARY=json.dumps(measurements()),UI=(HERE/'ui.js').read_text())
 for k,v in parts.items():
  assert '</script' not in v.lower()
  tag='__'+k+'__';assert ui.count(tag)==1
  ui=ui.replace(tag,v)
 dst=HERE/'channels.html'
 assert len(ui.encode())<20_000_000
 dst.write_text(ui)
 print(dst,dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
 flags=sys.argv[1:] or ['payload','render']
 if 'payload' in flags:payload()
 if 'render' in flags:render()
