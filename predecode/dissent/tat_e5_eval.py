"""Audit the standalone E5 Tatoeba controls; optional matching without coordinates."""
from tat import *
from summarize import dump
from scipy.optimize import linear_sum_assignment
OUT=Path('results/tat_hidden_e5')
OUT.mkdir(exist_ok=True,parents=True)
DIR=Path('../data/tatoeba')
def check(raw,S):
 rng=np.random.default_rng(5159)
 i,j=rng.permutation(len(S)),rng.permutation(len(S))
 t=S[i][:,j]
 csls=t+.5*(np.partition(-t,3,axis=1)[:,:4].mean(1,keepdims=True)+np.partition(-t,3,axis=0)[:4,:].mean(0,keepdims=True))
 seq=[(raw[0,i],j[t.argmax(1)]),(raw[1,j],i[t.argmax(0)]),(raw[2,i],j[csls.argmax(1)]),(raw[3,j],i[csls.argmax(0)])]
 left,right=linear_sum_assignment(t,maximize=True)
 seq.append((raw[4,i[left]],j[right]))
 delta=[int((a!=b).sum()) for a,b in seq]
 # Recomputed GEMM and FP32 ordering can break ties. Verify maximality separately.
 assert max(delta[:4])<=5
 for m,h,k in [(S,raw[0],0),(S.T,raw[1],1)]:
  assert np.max(m.max(1)-m[np.arange(len(m)),h])<=2e-6
 assert len(np.unique(raw[4]))==len(S)
 q=np.arange(len(S))
 assert abs(np.sum(S[q,raw[-1]],dtype='d')-np.sum(t[left,right],dtype='d'))<1.e-3
 return delta
def run(hidden=False):
 meta=json.loads((DIR/'tatoeba_e5.json').read_text())
 assert meta['dataset']=='4f65d2990c55534b6aa84eeb7da78b1f13c97426'
 ref=json.loads(Path('../data/e5/massive_e5.json').read_text())
 assert meta['weights']==ref['weights']
 audit=[]
 with np.load(DIR/'tatoeba_e5.npz') as z:
  for l in TLANGS:
   sha=ensure(l)
   assert sha==meta['langs'][l]['sha']
   _,_,iy,u=pair(l,n=1000,test=True)
   v=u[iy];data=dict(source=u,target=v);rows=[]
   n=len(u);p=z[l]
   assert p.shape==(5,n) and np.array_equal(np.sort(u),np.arange(n))
   X=z[l+'_x'];Y=z[l+'_y']
   assert X.shape==Y.shape==(n,384)
   d=check(p,X@Y.T)
   audit.append(dict(language=l,n=n,lr=d[0],rl=d[1],lr_csls4=d[2],rl_csls4=d[3],assignment=d[4]))
   score=(p==np.arange(n)).mean(1).round(5).tolist()
   assert score==meta['langs'][l]['score']
   for key,a,b in [('direct',0,1),('direct_csls4',2,3),('assignment',4,4)]:
    method='e5_'+key
    left=p[a];right=p[b] if a!=b else np.argsort(left)
    data[method+'_left']=np.argsort(v)[left[u]].astype('int32')
    data[method+'_right']=np.argsort(u)[right[v]].astype('int32')
    A=int((u==v[data[method+'_left']]).sum())
    B=int((v==u[data[method+'_right']]).sum())
    assert A==(left==np.arange(n)).sum() and B==(right==np.arange(n)).sum()
    rows.append(dict(language=l,sha=sha,method=method,n=n,left=A,right=B,score=(A+B)/(2*n)))
   dst=OUT/(l+'.npz')
   if dst.exists():
    with np.load(dst) as old:
     for k,x in data.items():assert np.array_equal(x,old[k])
     if 'e5_latent_bijection_left' in old:continue
   if hidden:
    G=z[l+'_left'][np.ix_(u,u)].astype('float32');H=z[l+'_right'][np.ix_(v,v)].astype('float32')
    W=latent(G,H,mode='squared')
    rows.append(dict(language=l,sha=sha,**evaluate('e5_latent',W,u,v,data)))
    rows.append(dict(language=l,sha=sha,**evaluate('e5_latent_bijection',assignment(W),u,v,data)))
   np.savez_compressed(dst,**data)
   dst.with_suffix('.json').write_text(json.dumps(rows,indent=2))
   print(l,[(r['method'],round(r['score'],4)) for r in rows],flush=True)
 dump('tatoeba_e5_audit',audit)
if __name__=='__main__':run('hidden' in sys.argv)
