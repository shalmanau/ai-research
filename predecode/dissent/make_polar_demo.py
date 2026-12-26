"""Small one-packet polarity experiment. No language prior or reference in solver."""
from pathlib import Path
import base64,hashlib,json,sys
D=Path('data/polar_demo.json')
HERE=Path('Jdemo')
NAMES={'ell':'Греческий','ru':'Русский','ko':'Корейский','tha':'Тайский'}
def prepare():
 import numpy as np
 data={}
 for lang,title in NAMES.items():
  with np.load(f'results/channel_packets/{lang}_main.npz') as z:
   buf=z['f16'].tobytes();n=len(z['rows'])
  with np.load(f'results/channel_polarity/main_{lang}.npz') as z:
   assert z['sha']==hashlib.sha256(buf).hexdigest()
   y=np.random.default_rng(int(z['seed'])).choice([-1,1],size=384)
   keys={m:z[m].tolist() for m in ['first','l1']}
  data[lang]=dict(title=title,n=n,packet=base64.b64encode(buf).decode(),audit=dict(truth=y.tolist(),**keys))
 D.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')))
def render():
 worker='const N=384,NN=N*N;\n'+(HERE/'subspace.js').read_text()+'\n'+(HERE/'polar_worker.js').read_text()
 Path('data/polar_worker.cjs').write_text(worker)
 data=json.loads(D.read_text())
 for v in data.values():del v['audit']
 template=(HERE/'polar.template').read_text()
 fields=dict(DATA=json.dumps(data,ensure_ascii=False,separators=(',',':')),ENGINE=json.dumps(worker,ensure_ascii=False),OPERATIONS=(HERE/'random_ops.js').read_text().split('function evaluateOrder')[0],SIGNS=(HERE/'polar_ops.js').read_text(),UI=(HERE/'polar_ui.js').read_text())
 for name,payload in fields.items():
  key='__'+name+'__';assert template.count(key)==1 and '</script' not in payload.lower()
  template=template.replace(key,payload)
 html=template.encode()
 assert len(html)<1_000_000 and b'"audit":' not in html
 (HERE/'polarity.html').write_bytes(html)
 print('Standalone file',len(html),hashlib.sha256(html).hexdigest())
if __name__=='__main__':
 flags=sys.argv[1:] or ['prepare','render']
 if 'prepare' in flags:prepare()
 if 'render' in flags:render()
