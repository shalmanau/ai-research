"""Recount nested prefix maps, optionally rebuilding the static prior and all its maps."""
from verify_odd_packet import ROOT,packet,direction,basis,solve,np
from collections import defaultdict
import hashlib,csv,sys
D=384
OUT=ROOT/'channel_odd_short'
def static_prior():
 from safetensors import safe_open
 file=ROOT.parent.parent/'cache/multilingual-e5-small/model.safetensors'
 with file.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477'
 with safe_open(str(file),framework='numpy') as f:
  def w(x):return f.get_tensor('encoder.layer.11.'+x).astype('d')
  g=w('attention.output.LayerNorm.weight')
  W2=w('output.dense.weight');W1=w('intermediate.dense.weight')
 # diag(D/gamma) is the post-projection row norm as all gamma values are positive.
 C=np.eye(D)-1./D
 M=C@(np.eye(D)+.5*W2@W1)@np.diag(g)@C
 d=np.linalg.norm(M,axis=1)
 U=np.linalg.svd(M,full_matrices=False)[0][:,-3:-1]
 with np.load(ROOT/'channel_odd/basis.npz') as z:V=z['static']
 assert np.allclose(U@U.T,V@V.T,atol=1.e-9)
 return direction(d[:,None]*np.column_stack([np.ones(D),U]))
def run(replay):
 rows=list(csv.DictReader((ROOT/'channel_odd_short_rows.csv').open()))
 records={(r['language'],int(r['n']),r['method']):r for r in rows}
 assert len(rows)==len(records)==309
 with np.load(OUT/'source.npz') as z:
  with np.load(ROOT/'channel_synthetic/uniform12.npz') as prior:assert np.array_equal(prior['f16'],z['1536'])
  sources={int(k):packet(z[k].tobytes()) for k in z.files if k.isdigit()}
 methods=('empirical','static','large')
 if replay:prior=static_prior()
 groups=defaultdict(list);count=0
 for l in sorted(set(r['language'] for r in rows)):
  dev=l in ('ko','ru');sizes=sorted(sources) if dev else (128,256,384,512,1536)
  assert l!='tha'
  with np.load(ROOT/f'channel_packets/{l}_main.npz') as z:
   p=z['permutation']
   if replay:H=packet(z['f16'].tobytes());y=direction(basis(H))
  for n in sizes:
   with np.load(OUT/f'{l}_{n}.npz') as raw:a=dict(raw)
   assert np.array_equal(p,a['permutation'])
   if n==1536:
    with np.load(ROOT/f'channel_odd_packet/{l}.npz') as prev:assert np.array_equal(prev['hybrid_graph'],a['static'])
    with np.load(ROOT/f'channel_synthetic_transfer/{l}_main.npz') as prev:assert np.array_equal(prev['map_uniform12'],a['empirical'])
    assert np.array_equal(a['empirical'],a['large'])
   for m in methods:
    pi=a[m];assert np.array_equal(np.sort(pi),np.arange(D))
    r=records[l,n,m]
    hit=int((p[pi]==np.arange(D)).sum());ok=int(a[m+'_accepted'])
    for k,v in dict(hits=hit,slots=D,perfect=int(hit==D),accepted=ok,false_accept=int(ok and hit<D)).items():
     assert v==int(r[k])
    groups['dev2' if dev else 'held17',n,m].append(r)
   if replay:
    q=solve(sources[n],H,prior,y)
    assert np.array_equal(q,a['static']),(l,n,int((q!=a['static']).sum()))
    count+=1
  print('Checked',l,len(sizes),'prefixes',flush=True)
 assert max(sum(int(r['hits']) for r in groups['dev2',n,'static']) for n in (256,384))>=384
 summary=[]
 for (g,n,m),items in sorted(groups.items()):
  assert len(items)==(2 if g=='dev2' else 17)
  row=dict(group=g,n=n,method=m,**{k:sum(int(r[k]) for r in items) for k in ('hits','slots','perfect','accepted','false_accept')})
  summary.append(row);print(row)
 with (ROOT/'channel_odd_short_summary.csv').open('w') as stream:
  w=csv.DictWriter(stream,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
 print('Checked',len(rows),'maps. Static replays',count)
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run('--replay' in sys.argv)
