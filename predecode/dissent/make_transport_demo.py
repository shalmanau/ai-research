"""Small independent offline demo of cross-domain channel recovery under quantization."""
import sys,json,hashlib,base64,csv
from pathlib import Path
from make_channel_demo import lower,enc,b64,EXAMPLES
HERE=Path('Jdemo')
DATA=Path('data/transport.json')
WORKER=Path('data/transport_worker.cjs')
def prepare():
 import numpy as np
 from scipy.special import ndtri
 from channels import train_head,c,TASKS,read
 W,classes=train_head()
 with np.load('../data/e5/massive_e5.npz') as raw,np.load('../data/tatoeba/tatoeba_e5.npz') as tat,np.load('results/channel_shift/ru_tat.npz') as z,np.load('results/channel_codec/ru_0.npz') as ref:
  assert np.array_equal(raw['en_dose_ids'],z['source'])
  X=raw['en_dose'];p=z['permutation']
  Y=tat['rus_x'][z['target']][:,p].copy()
  assert np.array_equal(p,ref['permutation'])
  i=np.argsort(p)
  K=c.corr(X)
  # Only the sealed Node test fixture has the experimental order and maps.
  H=c.corr(Y)[np.ix_(i,i)]
  assert K.shape==H.shape==(384,384)
  te=read('intents','ru','test')
  assert np.array_equal(np.array([int(t['id']) for t in te]),z['test'])
  samples=[dict(text=te[k]['text'],index=k,id=int(te[k]['id']),gold=z['gold'][:,k].tolist()) for k in EXAMPLES]
  for e in samples:assert classes[1][e['gold'][1]]==te[e['index']]['label']
  T=raw['ru_test'][list(EXAMPLES)]
  assert T.shape==(len(EXAMPLES),384)
  obj=dict(K=lower(K),H=lower(H),X=enc(X),T=enc(T),W=enc(W),normal=ndtri(np.arange(1,768)/768).tolist(),samples=samples)
  obj['wasm']=base64.b64encode((HERE/'engine.wasm').read_bytes()).decode()
  rawmap=json.loads(str(ref['transport']))
  test=dict(p=p.tolist(),reference=z['original'][:,list(EXAMPLES)].T.tolist(),maps={},hashes={},accepted={})
  for m in ['f32','f16','chol16','chol_mu8']:
   test['maps'][m]=ref['map_'+m].tolist()
   test['hashes'][m]=[rawmap[m][s]['sha'] for s in ['source','target']]
   test['accepted'][m]=json.loads(str(ref['metrics']))[m][0]
  with np.load('results/channel_reorient/ru.npz') as recv:
   assert np.array_equal(recv['permutation'],p)
   test['maps']['receiver']=recv['map_moment3'].tolist()
   test['accepted']['receiver']=json.loads(str(recv['metrics']))['moment3'][0]
  obj['audit']=test
 with Path('results/channel_codec_summary.csv').open() as f:
  obj['pool']={r['method']:{k:int(r[k]) for k in ['maps','bytes_per_matrix','hits','exact','accepted','accepted_wrong']} for r in csv.DictReader(f) if r['group']=='all20'}
 with Path('results/channel_reorient_summary.csv').open() as f:
  sets=[r for r in csv.DictReader(f) if r['group'] in ('dev2','other18') and r['method']=='moment3']
  assert len(sets)==2
  obj['pool']['receiver']={k:sum(int(r[k]) for r in sets) for k in ['maps','hits','exact','accepted','accepted_wrong']}
  obj['pool']['receiver']['bytes_per_matrix']=obj['pool']['f16']['bytes_per_matrix']
 data=json.dumps(obj,ensure_ascii=False,separators=(',',':'))
 DATA.write_text(data)
 print('Temporary fixture',DATA.stat().st_size,hashlib.sha256(DATA.read_bytes()).hexdigest(),flush=True)
def source():
 source=(HERE/'engine.js').read_text().split('function swapEigenvalues')[0]
 # Direct F16 can have small negative eigenvalues. Compute a larger shift
 # in the triangular solver while testing residuals against the raw matrix.
 assert source.count('i===j?1e-5:0')==1 and source.count('b<80;b++')==1
 source=source.replace('1e-5','1e-4').replace('b<80;b++','b<320;b++')
 source+='\n'+(HERE/'transport_worker.js').read_text()
 WORKER.write_text(source)
 return source
def render():
 worker=source()
 template=(HERE/'transport.template').read_text()
 labels=Path('demo/ui.js').read_text().split('const EX=')[0]
 obj=json.loads(DATA.read_text());del obj['audit']
 data=json.dumps(obj,ensure_ascii=False,separators=(',',':'))
 for k,code in dict(DATA=data,ENGINE=json.dumps(worker,ensure_ascii=False),OPERATIONS=(HERE/'transport_ops.js').read_text(),LABELS=labels,UI=(HERE/'transport_ui.js').read_text()).items():
  key='__'+k+'__'
  assert template.count(key)==1 and '</script' not in code.lower()
  template=template.replace(key,code)
 dst=HERE/'transport.html'
 assert len(template.encode())<5_000_000 and '"audit":' not in template
 dst.write_text(template)
 print('Standalone file',dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
 flags=sys.argv[1:] or ['prepare','render']
 if 'prepare' in flags:prepare()
 if 'source' in flags:source()
 if 'render' in flags:render()
