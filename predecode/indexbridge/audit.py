"""Cross-check metrics, least-squares equations, lexical ranking, anchors and saved results."""
from pathlib import Path
import numpy as np
import csv,sys,hashlib,time,re,math,json
from collections import Counter
from judge import PART,load_corpus

def manual_bm25(texts,queries):
 dt=[re.findall(r'\w+',x.casefold()) for x in texts]
 counts=[Counter(x) for x in dt]
 n=len(counts)
 leng=np.array([len(row) for row in dt],dtype='d')
 den=1.2*(.25+.75*leng/leng.mean())
 scores=[]
 for q in queries:
  row=np.zeros(n)
  for token in re.findall(r'\w+',q.casefold()):
   vec=np.fromiter((c.get(token,0) for c in counts),count=n,dtype='d')
   idf=math.log((n+1)/(np.count_nonzero(vec)+.5))
   row+=idf*2.2*vec/(den+vec)
  scores.append(row)
 return np.vstack(scores)
def zs(q):
 z=q-q.mean(axis=1,keepdims=True)
 return z/np.maximum(np.sqrt((z*z).mean(axis=1,keepdims=True)),1.e-7)
def prefix(s,p):
 ranks=np.sort(s,axis=1)[:,-1:-11:-1]
 vals=s[np.arange(len(p))[:,None],p]
 # FP64 normal equations vs FP32 fit. Allow only an indistinguishable score tie.
 diff=float(abs(ranks-vals).max())
 if diff>8.e-4:raise AssertionError(('top10 score discrepancy',diff))
 return diff

def verify(task,limit,complete=True):
 folder=Path('results')/f'n{limit}'
 data,bank=load_corpus(task,limit)
 n=len(data['docs'])
 qs=data['query_ids'][PART:]
 nq=len(qs)
 assert (n,nq)==({'scifact':(5183,300),'nfcorpus':(3633,323)}[task])
 docs={v:i for i,v in enumerate(data['doc_ids'])}
 grades=np.zeros((nq,n),dtype='i2')
 ideal=np.empty(nq)
 for i,item in enumerate(data['qrels'][PART:]):
  for key,val in item.items():grades[i,docs[key]]=val
  ideal[i]=sum(v/math.log2(2+j) for j,v in enumerate(sorted(item.values(),reverse=True)[:10]))
 check=np.random.default_rng(746893).permutation(nq)[:9]
 B=zs(manual_bm25(data['docs'],[data['queries'][PART+i] for i in check]))
 dc=np.array([1./math.log2(2+i) for i in range(10)])
 totals=(grades>0).sum(axis=1)
 count=0;deltas=[];hashes={};cost=[]
 for old in ('mini','e5'):
  new='mini' if old=='e5' else 'e5'
  base=task+'_'+old+'_';files=sorted(folder.glob(base+'*.npz'))
  if complete:
   required=[base+k+'.npz' for k in ('all','u02','u10a','u10b','u10c','u20','fps10')]
   assert set(required)<=set(f.name for f in files)
  X=bank[old]['docs'].astype('d')
  X-=X.mean(axis=0)
  X/=np.sqrt(np.mean(np.einsum('ij,ij->i',X,X)))
  d=X.shape[1];eye=np.eye(d)
  prior=np.linalg.solve(X.T@X+eye*(n/d),X.T@B.T)
  q=bank[new]['queries'][PART+check].astype('d')
  seen={}
  for p in files:
   view=p.stem[len(base):]
   with np.load(p,allow_pickle=False) as z:
    names=z['names'].tolist();g=z['metrics'];ids=z['top10'].astype('i4')
    assert ids.shape==(len(names),nq,10) and g.shape==(len(names),3,nq)
    assert ids.min()>=0 and ids.max()<n and (np.diff(np.sort(ids,axis=-1),axis=-1)>0).all()
    assert np.isfinite(g).all() and g.min()>=0 and g.max()<=1
    assert len(set(names))==len(names)
    true=grades[np.arange(nq)[None,:,None],ids]
    dcg=(true@dc)/ideal[None,:]
    rr=((true>0)/(1+np.arange(10))).max(axis=-1)
    assert np.allclose(g[:,0],dcg,atol=2.e-7) and np.allclose(g[:,2],rr,atol=2.e-7)
    recall=g[:,1]*totals
    assert np.max(abs(recall-np.rint(recall)))<1.e-4
    assert np.all(np.rint(recall)>=(true>0).sum(-1)) and np.all(np.rint(recall)<=100)
    with p.with_suffix('.csv').open() as f:
     summary=list(csv.DictReader(f))
    assert names==[line['name'] for line in summary]
    for i,rec in enumerate(summary):
     assert int(rec['n'])==nq
     diff=[float(rec[k])-g[i,kidx].astype('d').mean() for kidx,k in enumerate(['ndcg','recall','mrr'])]
     assert max(map(abs,diff))<3.e-7
    if view=='all':
     for method,s in [('bm25',B),('prior',prior.T@X.T),('update',q@bank[new]['docs'].astype('d').T)]:
      deltas.append(prefix(s,ids[names.index(method),check]))
    elif view.startswith(('era_','hv_')):
     assert len(z['loss'])==(20 if view.startswith('era_') else 40)
     assert np.isfinite(z['loss']).all()
     assert np.array_equal(z['anchors'],np.random.default_rng(int(z['seed'])).permutation(n)[:math.ceil(n/10)])
    else:
     a=z['anchors'].astype('i4');m=len(a)
     assert len(set(a))==m and a.min()>=0 and a.max()<n
     if view!='fps10':
      seed={'u10b':444092,'u10c':444093}.get(view,444091)
      assert np.array_equal(a,np.random.default_rng(seed).permutation(n)[:m])
     else:
      assert a[0]==np.random.default_rng(444091).permutation(n)[0]
      Y=bank[old]['docs']
      best=np.full(n,-np.inf)
      for j in range(1,len(a)):
       best=np.maximum(best,Y@Y[a[j-1]])
       assert best[a[j]]-best.min()<1.e-5
     pct={'u02':.02,'u20':.2}.get(view,.10)
     assert len(a)==math.ceil(n*pct)
     full=bank[new]['used'][:n]
     assert tuple(z['tokens'])==(full[a].sum(),full.sum())
     cost.append(dict(task=task,old=old,new=new,view=view,documents=n,updated=m,ratio=m/n,
                      total_tokens=full.sum(),updated_tokens=full[a].sum(),token_ratio=full[a].sum()/full.sum(),
                      truncated=int((bank[new]['lengths'][:n]>limit).sum())))
     U=X[a].copy();U-=U.mean(0)
     s=zs(q@bank[new]['docs'][a].astype('d').T)
     # Independent primal normal equations in double precision.
     design=U.T@U+eye*(m/d)
     zstar=np.linalg.solve(design,U.T@s.T+(m/d)*prior)
     plain=np.linalg.solve(design,U.T@s.T)
     for method,v in [('posterior',zstar.T@X.T),('ridge_score',plain.T@X.T),('posterior+bm',zs(zstar.T@X.T)+B)]:
      deltas.append(prefix(v,ids[names.index(method),check]))
     # Independent full Recall@100 for the checked queries, allowing exact ties between duplicates.
     approx=zstar.T@X.T
     for i,ix in enumerate(check):
      cut=np.partition(approx[i],-100)[-100]
      r=np.rint(g[names.index('posterior'),1,ix]*totals[ix])
      relevant=grades[ix]>0
      assert np.count_nonzero(relevant&(approx[i]>cut+5.e-4))<=r<=np.count_nonzero(relevant&(approx[i]>=cut-5.e-4))
     seen[view]=a
    count+=len(names)*nq
    hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
  if complete:assert np.array_equal(seen['u20'][:len(seen['u10a'])],seen['u10a']) and np.array_equal(seen['u10a'][:len(seen['u02'])],seen['u02'])
 if cost:
  with (folder/f'{task}_cost.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=cost[0]);w.writeheader();w.writerows(cost)
 report=dict(task=task,limit=limit,score_rows=count,fp64_rank_replays=len(deltas)*len(check),max_rank_gap=max(deltas),hashes=hashes)
 (folder/f'{task}_audit.json').write_text(json.dumps(report,indent=2))
 print(task,limit,count,'queries with nDCG and MRR checked,',len(deltas)*len(check),'independent FP64 top-10 replays. Max score difference',max(deltas),flush=True)
if __name__=='__main__':
 for task in (sys.argv[2:] or ['scifact','nfcorpus']):verify(task,int(sys.argv[1]))
