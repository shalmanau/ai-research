"""Portable F16 no-text reference demonstration based on archived matrices only."""
from pathlib import Path
import base64,csv,hashlib,json,sys
HERE=Path('Jdemo')
DATA=Path('data/random.json')
WORKER=Path('data/random_worker.cjs')
NAMES={'ru':'Русский','ko':'Корейский','ell':'Греческий','vie':'Вьетнамский','ukr':'Украинский','bel':'Белорусский','pes':'Персидский','de':'Немецкий','es':'Испанский','fr':'Французский','it':'Итальянский','pt':'Португальский','tr':'Турецкий','ar':'Арабский','ja':'Японский','zh-CN':'Китайский','hi':'Хинди','he':'Иврит','id':'Индонезийский','tha':'Тайский'}
SOURCES={'uniform12':'channel_synthetic/uniform12','normal12':'channel_synthetic/normal12','real_moment3':'channel_packets/en_train'}
def b64(buf):return base64.b64encode(buf).decode()
def read(ref):
 import numpy as np
 with np.load(Path('results')/(ref+'.npz')) as f:return dict(f)
def prepare():
 import numpy as np
 from scipy.special import ndtri
 data=dict(normal=ndtri(np.arange(1,768)/768).tolist(),wasm=b64((HERE/'engine.wasm').read_bytes()),names=NAMES)
 data['source']={k:b64(read(v)['f16'].tobytes()) for k,v in SOURCES.items()}
 data['sample']=np.random.default_rng(122317).integers(4,250037,(3,12),dtype='int64').tolist()
 rows={(r['language'],r['method']):r for r in csv.DictReader(Path('results/channel_synthetic_maps.csv').open()) if r['cohort']=='main'}
 data['stats']={m:[] for m in SOURCES}
 for r in csv.DictReader(Path('results/channel_synthetic_summary.csv').open()):
  if r['cohort']=='main' and r['group']=='transfer' and r['method'] in SOURCES:
   data['stats'][r['method']]=[int(r[k]) for k in ('hits','slots','perfect','runs')]
 data.update(target={},audit={})
 i,j=np.tril_indices(384)
 for l in NAMES:
  z=read('channel_packets/'+l+'_main')
  p=z['permutation']
  inv=np.argsort(p)
  H=np.zeros((384,384),dtype='<u2')
  H[i,j]=H[j,i]=z['f16'].view('<u2')
  canonical=H[np.ix_(inv,inv)]
  assert np.array_equal(canonical[np.ix_(p,p)],H)
  data['target'][l]=dict(input=b64(canonical[i,j].tobytes()),n=len(z['rows']))
  data['audit'][l]=dict(perm=p.tolist(),sha=hashlib.sha256(z['f16'].tobytes()).hexdigest(),
   hits={m:int(rows[l,m]['hits']) for m in SOURCES},accepted={m:bool(int(rows[l,m]['accepted'])) for m in SOURCES})
 DATA.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')))
 print('Temporary fixture',DATA.stat().st_size)
def source():
 source=(HERE/'engine.js').read_text().split('function bottomVectors')[0]
 source+=(HERE/'subspace.js').read_text()+'\n'+(HERE/'transport_worker.js').read_text()
 WORKER.write_text(source)
 return source
def render():
 worker=source()
 template=(HERE/'random.template').read_text()
 obj=json.loads(DATA.read_text());del obj['audit']
 data=json.dumps(obj,ensure_ascii=False,separators=(',',':'))
 for k,code in dict(DATA=data,ENGINE=json.dumps(worker,ensure_ascii=False),OPERATIONS=(HERE/'random_ops.js').read_text(),UI=(HERE/'random_ui.js').read_text()).items():
  key='__'+k+'__'
  assert template.count(key)==1 and '</script' not in code.lower()
  template=template.replace(key,code)
 dst=HERE/'random.html'
 assert len(template.encode())<5_000_000 and '"audit":' not in template
 dst.write_text(template)
 print('Standalone file',dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
 flags=sys.argv[1:] or ['prepare','render']
 if 'prepare' in flags:prepare()
 if 'source' in flags:source()
 if 'render' in flags:render()
