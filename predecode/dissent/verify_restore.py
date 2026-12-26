"""Recount fresh calibration maps, MASSIVE and all extra STS scores."""
from pathlib import Path
import numpy as np
import csv,gzip,json,re,sys
OUT=Path('results/compact_restore');PREV=Path('results/channel_perturb')
SHARED=('full','skip','project','teacher')
EXTRA=('teacher_project','teacher_random','random_skip','optimized','rank3','rank4','full_project','full_random')
ALL=SHARED+EXTRA;D=384
def load(path):
 with np.load(path) as a:return dict(a)
def write(name,items):
 with (OUT.parent/f'compact_restore_{name}.csv').open('w') as stream:
  w=csv.DictWriter(stream,fieldnames=items[0]);w.writeheader();w.writerows(items)
def canon(s):return ' '.join(re.findall(r'\w+',s.lower()))
def score_sts():
 from similarity_inputs import read
 from scipy.stats import spearmanr,pearsonr
 history=read();rows=[];summary=[]
 for k,data in history.items():
  values=np.array([float(r['score']) for r in data])
  old=load(OUT.parent/f'compact_similarity/{k}.npz')
  fresh=load(OUT/f'sts_{k}.npz')
  assert len(old)==160 and len(fresh)==16
  for e in ALL:
   for m in ['direct','mixed']:
    x=(old if e in SHARED else fresh)[e+'_'+m]
    assert len(x)==len(values) and np.isfinite(x).all() and np.max(abs(x))<=1.00001
    rows.append(dict(language=k,edit=e,condition=m,n=len(x),spearman=spearmanr(x,values).statistic,pearson=pearsonr(x,values).statistic))
 primary=list(csv.DictReader((OUT.parent/'compact_similarity_rows.csv').open()))
 for g in ['sts-b','sts17']:
  for e in ALL:
   for m in ['direct','mixed']:
    pool=[r for r in rows if (r['language']=='sts-b')==(g=='sts-b') and r['edit']==e and r['condition']==m]
    assert len(pool)==(1 if g=='sts-b' else 11)
    if e in SHARED:
     for r in pool:
      q=next(x for x in primary if x['language']==r['language'] and x['subset']=='all' and x['condition']==m and x['edit']==e)
      assert abs(r['spearman']-float(q['spearman']))<1.e-10 and abs(r['pearson']-float(q['pearson']))<1.e-10
    summary.append(dict(dataset=g,edit=e,condition=m,n=sum(r['n'] for r in pool),files=len(pool),spearman=np.mean([r['spearman'] for r in pool]),pearson=np.mean([r['pearson'] for r in pool])))
 write('sts',rows);write('sts_summary',summary)
 print('Checked 288 language and treatment combinations for semantic similarity.')
def run(replay):
 from verify_odd_packet import packet,direction,basis,solve
 train={int(d['id']):canon(d['text']) for d in map(json.loads,gzip.open('data/massive-en-train.json.gz','rt'))}
 cal=load(OUT/'calibration.npz');g=load(OUT/'operators.npz')
 assert cal['archive_error']<5.e-5
 src=cal['training'];tgt=cal['calibration']
 assert len(src)==len(tgt)==len(set(src))==len(set(tgt))==1536
 assert set(g['training'])==set(src) and not set(src)&set(tgt)
 assert len({train[i] for i in tgt})==1536 and not {train[i] for i in tgt}&{train[i] for i in src}
 assert np.array_equal(tgt,load(OUT.parent/'channel_packets/en_train.npz')['rows'])
 for name in ('V','U'):
  x=g[name];assert np.allclose(x.T@x,np.eye(2)) and np.allclose(x.sum(0),0.)
 assert np.allclose(g['V'].T@g['optimized_H'],0.)
 if replay:
  K=packet(load(OUT.parent/'channel_synthetic/uniform12.npz')['f16'].tobytes());x=direction(basis(K))
 maps=[];tasks=[];results={};max_error=0.
 for e in ALL:
  q=load(OUT/f'map_{e}.npz')
  for i in range(4):
   p=cal[f'p{i}'];order=q[f'order_{i}'];ok=int(q[f'accepted_{i}'])
   assert np.array_equal(p,np.random.default_rng(847103+37*i).permutation(D))
   assert np.array_equal(np.sort(order),np.arange(D))
   H=packet(cal[f'{e}_f16_{i}'].tobytes())
   if replay:assert np.array_equal(order,solve(K,H,x,direction(basis(H)))),(e,i)
   correct=int(sum(p[order]==np.arange(D)))
   results[e,str(i)]=correct
   maps.append(dict(edit=e,block=i,n=1536 if i==3 else 512,hits=correct,perfect=int(correct==D),accepted=ok,false_accept=int(ok and correct<D)))
  print(e,[q['hits'] for q in maps[-4:]],flush=True)
 for l in ['en','ko']:
  orig=load(PREV/f'queries_{l}.npz');new=load(OUT/f'queries_{l}.npz')
  assert np.array_equal(orig['ids'],new['ids']) and np.array_equal(orig['train'],src)
  assert len(set(orig['ids']))==2974 and not (set(src)|set(tgt))&set(orig['ids'])
  for e in ALL:
   direct=new[e+'_direct']
   assert direct.shape==(2,2974)
   if e in SHARED:assert np.array_equal(direct,orig['direct_'+e])
   if e in ['project','teacher_project','optimized','full_project']:
    max_error=max(max_error,float(np.max(abs(new[e+'_kernel']))))
   for which in ['direct','0','1','2','3']:
    hits=results.get((e,which),D);reply=new[e+'_'+which]
    if hits==D:assert np.array_equal(reply,direct)
    assert np.min(reply)>=0 and np.max(reply[0])<18 and np.max(reply[1])<60
    for label,idx in [('all',np.ones(2974,'?')),('fresh',orig['fresh'])]:
     for j,t in enumerate(('topic','intent')):
      pred=reply[j,idx];gold=orig['gold'][j,idx];old=orig['direct_full'][j,idx]
      okay=pred==gold;prior=old==gold
      tasks.append(dict(language=l,task=t,edit=e,block=which,subset=label,n=len(pred),hits=hits,accuracy=okay.mean(),correct=int(okay.sum()),native_agreement=(pred==old).mean(),direct_agreement=(pred==direct[j,idx]).mean(),gained=int(sum(okay&~prior)),lost=int(sum(prior&~okay)),vector_cosine=np.mean(new[e+'_cos'][idx].astype('d'))))
 assert len(maps)==48 and len(tasks)==480 and max_error<1.e-6
 write('maps',maps);write('tasks',tasks)
 print('Checked 48 fresh maps, 480 task rows. Maximum kernel error:',max_error,'Replay:',replay)
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 if '--sts-only' not in sys.argv:run('--replay' in sys.argv)
 if '--skip-sts' not in sys.argv:score_sts()
