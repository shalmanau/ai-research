"""Offline recount of all 3×3 anonymous retrieval pairs. Uses no models or original corpora."""
import numpy as np
from pathlib import Path
import csv,json
from collections import defaultdict
ROOT=Path(__file__).resolve().parent/'results'
LANGS='cmn rus jpn deu fra spa ita por tur ara heb hin kor ell vie tha ukr bel pes ind'.split()
MODELS=['e5','labse','qe'];REPEAT=['cmn','rus','tha']
METHODS={(a+'_'+b if (a,b)!=('e5','e5') else 'e5_latent'):(a,b) for a in MODELS for b in MODELS}
DIRECT=[m+'_'+rule for m in MODELS for rule in ['direct','direct_csls4','assignment']]
def write(name,rows):
 with (ROOT/(name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def read(l,folder):
 with np.load(ROOT/f'tat_hidden{folder}/{l}.npz') as raw:z=dict(raw)
 entries=json.loads((ROOT/f'tat_hidden{folder}/{l}.json').read_text())
 assert len(set(r['sha'] for r in entries))==1 and all(r['language']==l for r in entries)
 u,v=z['source'],z['target'];n=len(u)
 assert n==(548 if l=='tha' else 1000)
 if folder=='_order':
  rng=np.random.default_rng(106091+97*REPEAT.index(l))
  i,j=rng.permutation(n),rng.permutation(n)
 else:
  rng=np.random.default_rng(111);i=rng.choice(n,n,replace=False);j=i[rng.permutation(n)]
 assert np.array_equal(u,i) and np.array_equal(v,j)
 out={}
 for r in entries:
  m=r['method']
  a=z[m+'_left'];b=z[m+'_right']
  assert a.shape==b.shape==(n,) and min(a.min(),b.min())>=0 and max(a.max(),b.max())<n
  if m.endswith(('_bijection','_assignment')):assert np.array_equal(b[a],np.arange(n))
  left=v[a][np.argsort(u)];right=u[b][np.argsort(v)]
  assert np.sum(left==np.arange(n))==r['left'] and np.sum(right==np.arange(n))==r['right']
  assert np.isclose((r['left']+r['right'])/(2*n),r['score'],atol=1.e-10)
  assert m not in out
  out[m]=np.stack([left,right])
 return out,z.get('unique'),entries[0]['sha']
def run():
 rows=[];g=defaultdict(list);rep=[];count=0
 inventory={row['language']:row for row in csv.DictReader((ROOT/'tatoeba_inventory.csv').open())}
 for l in LANGS:
  total={};sha=mask=None
  for folder in ('_e5','','_cross'):
   got,u,h=read(l,folder)
   if sha is not None:assert h==sha
   assert not set(total)&set(got)
   total.update(got);sha=h
   if folder=='_cross':mask=u
  assert set(total)==set(DIRECT)|set(METHODS)|{m+'_bijection' for m in METHODS}
  n=len(mask);count+=n
  assert int(inventory[l]['unique'])==int(mask.sum())
  for m,z in total.items():
   ok=z==np.arange(n)
   row=dict(language=l,method=m,n=n,left=int(ok[0].sum()),right=int(ok[1].sum()),accuracy=ok.mean(),eligible=int(mask.sum()),eligible_correct=int(ok[:,mask].sum()),eligible_accuracy=ok[:,mask].mean())
   rows.append(row);g[m].append(row)
  if l in REPEAT:
   changed,keys,h=read(l,'_order')
   assert np.array_equal(keys,mask) and h==sha and len(changed)==18
   for m,code in changed.items():
    ref=total[m]
    rep.append(dict(language=l,method=m,queries=code.size,agreement=int((ref==code).sum()),accuracy=(code==np.arange(n)).mean(),initial=(ref==np.arange(n)).mean()))
 assert count==19548
 summary=[];ci=[]
 for m,items in g.items():
  values=np.array([r['accuracy'] for r in items])
  eligible=sum(r['eligible'] for r in items)
  summary.append(dict(method=m,languages=len(items),sentences=count,queries=count*2,correct=sum(r['left']+r['right'] for r in items),
                      score=values.mean(),median=np.median(values),pooled=sum(r['left']+r['right'] for r in items)/(2*count),
                      eligible=eligible,eligible_pooled=sum(r['eligible_correct'] for r in items)/(2*eligible),eligible_score=np.mean([r['eligible_accuracy'] for r in items])))
  base=m.removesuffix('_bijection')
  if base in METHODS:
   src,tgt=METHODS[base]
   ref=src+'_direct'
   diff=values-np.array([r['accuracy'] for r in g[ref]])
   lo,hi=np.quantile(np.random.default_rng(570019).choice(diff,(10000,len(diff))).mean(1),[.025,.975])
   ci.append(dict(method=m,source_encoder=src,target_encoder=tgt,baseline=ref,difference=diff.mean(),lower=lo,upper=hi))
  print(m,len(items),round(values.mean()*100,3),round(summary[-1]['eligible_score']*100,3))
 assert len(rep)==54 and len(rows)==540 and len(ci)==18
 write('tatoeba_neural',rows);write('tatoeba_neural_summary',summary);write('tatoeba_neural_ci',ci);write('tatoeba_shuffle',rep)
 print('Checked',count,'paired rows,',len(rows),'model-language scores and',len(rep),'ordering checks.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run()
