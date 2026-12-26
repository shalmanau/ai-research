"""Re-run the same GW regularization selection with stabilized marginal solving."""
from stabilized import *
DEV_LANGS='de es ru ar zh-CN ja'.split()
GRID=(1e-5,5e-5,1e-4,2e-4,5e-4)
DEV=Path('results/tuned_validation');OUT=Path('results/tuned')
for root in (DEV,OUT):root.mkdir(exist_ok=True,parents=True)
def trial(G,H,L,M,lam,warm):
 init=sink(graph_seed(G,H,L,M)) if warm else None
 return exact(G,H,lam,init,mx=40)[:2]
def validate():
 for l in DEV_LANGS:
  G,H,L,M,u,v,*_=prep(True,l)
  for seed in (0,1):
   for j,lam in enumerate(GRID):
    p=DEV/f'{l}_{seed}_{j}.json'
    if p.exists():continue
    V,stats=trial(G,H,L,M,lam,seed)
    row=dict(language=l,seed=seed,lam=lam,**stats,score=evaluate('direct',V,u,v,{})['score'],score_opt=evaluate('projected',assignment(V),u,v,{})['score'])
    p.write_text(json.dumps(row,indent=2));print(row,flush=True)
def pick():
 rows=[json.loads(p.read_text()) for p in DEV.glob('*.json')]
 assert len(rows)==len(DEV_LANGS)*len(GRID)*2
 vals=[]
 for s in (0,1):
  vals.append([float(np.mean([r['score'] for r in rows if r['lam']==lam and r['seed']==s])) for lam in GRID])
 chosen=tuple(GRID[np.argmax(v)] for v in vals)
 print('validation direct scores',vals,'chosen',chosen,flush=True)
 return chosen
def test():
 choices=pick()
 for l in LANGS:
  k=OUT/(l+'.json')
  if k.exists():continue
  G,H,L,M,u,v,*_=prep(False,l)
  arr=dict(source=u,target=v);rows=[]
  for seed,lam in enumerate(choices):
   name='gw_tuned'+('_warm' if seed else '')
   old=name.replace('_tuned','_stable')
   reuse=Path('results/stable')/(l+'.json')
   if lam==selection()[seed] and reuse.exists():
    with np.load(reuse.with_suffix('.npz')) as z:
     assert np.array_equal(u,z['source']) and np.array_equal(v,z['target'])
     for suffix in ('','_opt'):
      rows.append(dict(next(x for x in json.loads(reuse.read_text()) if x['method']==old+suffix),method=name+suffix))
      for tag in ('_left','_right','_conf1','_conf2'):arr[name+suffix+tag]=z[old+suffix+tag]
   else:
    V,stats=trial(G,H,L,M,lam,seed)
    for m,P in ((name,V),(name+'_opt',assignment(V))):rows.append(dict(language=l,**stats,**evaluate(m,P,u,v,arr)))
  print(l,[(x['method'],x['score']) for x in rows],flush=True)
  np.savez_compressed(k.with_suffix('.npz'),**arr)
  k.write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 if 'dev' in sys.argv:validate()
 if 'test' in sys.argv:test()
