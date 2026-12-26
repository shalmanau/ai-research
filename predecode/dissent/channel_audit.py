"""Re-score all saved channels using the raw dataset and a paired-ID bootstrap.

No imports of the model fitting, sample preparation or matching code.
Read only local gzips and NPZ archives. CPU one thread.
"""
import csv,gzip,hashlib,json,re,sys,time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_solve,cho_factor
from publication import draws
from summarize import dump

E5=Path('../data/e5')
BASE=Path('results/channels')
LANGS='de es ru fr it pt nl pl tr ar ja zh-CN ko hi he id'.split()
TASKS=('massive','intents')
CONDS=('full','strict','small','noise')
METHODS='initializer coarse raw mid fine scramble degree gw_scaled marginal marginal_dense connected broken'.split()
D=384
def raw(task,l,split,key=None):
 p=Path('data')/(f'{task}-{l}-{split}.json.gz')
 if key:
  h=json.loads((E5/'massive_e5.json').read_text())['info'][key]['sha']
  assert hashlib.sha256(p.read_bytes()).hexdigest()==h
 data=[json.loads(line) for line in gzip.open(p,'rt')]
 flat={int(x['id']):x for x in data}
 assert len(data)==len(flat)
 return flat

def canon(x):
 return ' '.join(re.findall(r'\w+',x.lower()))
def replay_head(en_ids,X):
 # Multiple right-hand sides, explicit Cholesky instead of a generic SPD solver.
 y=[];names=[]
 for task in TASKS:
  tr=raw(task,'en','train')
  names.append(sorted(set(q['label'] for q in tr.values())))
  k={q:i for i,q in enumerate(names[-1])}
  y.append(np.eye(len(k),dtype='f')[[k[tr[j]['label']] for j in en_ids]])
 assert [len(z) for z in names]==[18,60]
 A=(.5*(1+X@X.T))**16
 A[np.diag_indices(len(A))]+=.1
 W=cho_solve(cho_factor(A),np.hstack(y))
 return names,W
def predict(x,w,t):
 scores=((1+t@x.T)*.5)**16@w
 return np.stack((scores[:,:18].argmax(1),scores[:,18:].argmax(1))).astype('int16')
def equal(a,b):
 assert np.array_equal(a,b), (np.shape(a),np.shape(b), np.sum(a!=b))
def truth(l,test,names):
 g=[]
 for i,task in enumerate(TASKS):
  by=raw(task,l,'test',l+'_test' if i==0 else None)
  assert len(by)==len(test) and set(by)==set(test)
  if i==0:equal(list(by),test)
  col={q:j for j,q in enumerate(names[i])}
  g.append([col[by[k]['label']] for k in test])
 return np.asarray(g,dtype='int16')
def audit(conditions,check='sample'):
 start=time.perf_counter();rows=[];details={};masks=[]
 records={};shared=None
 boot=draws(2974)
 rawen=raw('massive','en','train','en_dose')
 test_en=raw('massive','en','test')
 with np.load(E5/'massive_e5.npz') as e:
  train=e['en_dose_ids'];X=e['en_dose']
  assert X.shape==(1536,D)
  assert len(set(train))==len(train)==1536 and set(train)<=set(rawen)
  names,W=replay_head(train,X)
  for n,l in enumerate(LANGS):
   cal=e[l+'_train_ids'];test=e[l+'_test_ids'];testdata=e[l+'_test']
   assert testdata.shape==(2974,D)
   rawlocal=raw('massive',l,'train',l+'_train')
   assert set(rawen)==set(rawlocal)
   assert len(set(cal))==len(cal)==1536 and set(cal)<=set(rawlocal)
   assert not (set(cal)&set(train) or set(cal)&set(test) or set(test)&set(train))
   dup=[]
   for table in (rawen,rawlocal):
    seen={canon(table[i]['text']) for i in train}
    dup.append(np.array([canon(table[i]['text']) in seen for i in cal]))
   valid=~(dup[0]|dup[1])
   if shared is None: shared=test
   equal(test,shared)
   G=truth(l,test,names)
   test_local=raw('massive',l,'test',l+'_test')
   Y=predict(X,W,testdata)
   seed=731389+71*n
   p=np.random.default_rng(seed).permutation(D)
   replay={tuple(np.arange(D)):Y}
   chosen=np.sort(np.random.default_rng(62534+n).choice(len(test),64,replace=False))
   for cond in conditions:
    key=l+'_'+cond
    group=json.loads((BASE/(key+'.json')).read_text())
    assert len(group)==len(METHODS)*2
    with np.load(BASE/(key+'.npz')) as file: store=dict(file)
    eq=np.ones(len(cal),bool)
    if cond=='strict':eq=valid
    if cond=='small':eq[512:]=False
    # Auxiliary duplicate-free diagnostic. Includes normalized hidden
    # languages on both calibration sides. Never changes the query set.
    query_repeat=[]
    for base,new in ((rawen,test_en),(rawlocal,test_local)):
     seen={canon(base[k]['text']) for k in np.r_[train,cal[eq]]}
     query_repeat.append(np.array([canon(new[k]['text']) in seen for k in test]))
    fresh=~(query_repeat[0]|query_repeat[1])
    equal(store['training'],train); equal(store['calibration'],cal[eq]); equal(store['test'],test)
    equal(store['gold'],G); equal(store['original'],Y); equal(store['permutation'],p)
    equal(store['map_connected'],np.argsort(p)); equal(store['map_broken'],np.arange(D))
    assert set(k[4:] for k in store if k.startswith('map_'))==set(METHODS)
    assert set(k[5:] for k in store if k.startswith('pred_'))==set(METHODS)
    for m in METHODS:
     pm=store['map_'+m];equal(np.sort(pm),np.arange(D))
     actual=p[pm];hit=(actual==np.arange(D))
     decisions=store['pred_'+m]
     assert decisions.shape==(len(TASKS),len(test))
     if check=='all' or m in ('connected','coarse','broken'):
      if tuple(actual) not in replay:replay[tuple(actual)]=predict(X,W,testdata[:,actual].copy())
      equal(replay[tuple(actual)],decisions);n_replay=len(test)
     else:
      # Independent subset of non-headline control decisions.
      y=predict(X,W,testdata[chosen][:,actual].copy())
      equal(y,decisions[:,chosen]);n_replay=len(chosen)
     for i,task in enumerate(TASKS):
      truth_ok=Y[i]==G[i]
      good=decisions[i]==G[i];match=decisions[i]==Y[i]
      assert 0<=decisions[i].min()<=decisions[i].max()<len(names[i])
      lost=int((truth_ok&~good).sum());gain=int((~truth_ok&good).sum())
      shifted=int((~match&~truth_ok&~good).sum())
      assert int(match.sum())+lost+gain+shifted==len(test)
      assert int(good.sum())==truth_ok.sum()+gain-lost
      r,=[r for r in group if r['task']==task and r['method']==m]
      facts=dict(language=l,condition=cond,source_n=len(train),target_n=int(eq.sum()),common_ids=0,hidden_en_repeated=int(sum(dup[0]&eq)),hidden_target_repeated=int(sum(dup[1]&eq)),hidden_either_repeated=int(sum(~valid&eq)),seed=seed,noise_std_multiplier=float(cond=='noise'),n=len(test),channels=D,correct_channels=int(hit.sum()),channel_fraction=float(hit.mean()),correct=int(good.sum()),score=float(good.mean()),equal_original=int(match.sum()),original_agreement=float(match.mean()),lost=lost,gained=gain,wrong_changed=shifted,test_source_common=0,test_calibration_common=0)
      for k,v in facts.items():assert r[k]==v,(key,k,r[k],v)
      broken=(store['pred_broken'][i]==G[i]).mean()
      assert abs(r['drop_recovered']-(good.mean()-broken)/(truth_ok.mean()-broken))<1e-12
      rows.append(dict(language=l,condition=cond,method=m,task=task,n=len(test),correct=int(good.sum()),agreement=int(match.sum()),correct_channels=int(hit.sum()),replayed=n_replay,repeat_en=int(query_repeat[0].sum()),repeat_local=int(query_repeat[1].sum()),fresh_n=int(fresh.sum()),fresh_correct=int(good[fresh].sum()),fresh_agreement=int(match[fresh].sum())))
      records[cond,l,m,task]=good.astype('f')
   print(l,len(rows),'decision rows','unique full model replays',len(replay),'seconds',round(time.perf_counter()-start),flush=True)
 with open('results/channel_summary.csv') as f:summary=list(csv.DictReader(f))
 ci=[];duplicates=[]
 for cond in conditions:
  for t in TASKS:
   ref=np.stack([records[cond,l,'coarse',t] for l in LANGS])
   for m in METHODS:
    preds=np.stack([records[cond,l,m,t] for l in LANGS])
    block=[x for x in rows if x['condition']==cond and x['task']==t and x['method']==m]
    row,=[r for r in summary if r['condition']==cond and r['task']==t and r['method']==m]
    assert int(row['correct'])==sum(r['correct'] for r in block)==int(preds.sum())
    assert int(row['equal_original'])==sum(r['agreement'] for r in block)
    assert int(row['correct_channels'])==sum(r['correct_channels'] for r in block)
    fresh_n=sum(q['fresh_n'] for q in block);fresh_correct=sum(q['fresh_correct'] for q in block)
    duplicates.append(dict(condition=cond,task=t,method=m,n=preds.size,repeat_en=sum(q['repeat_en'] for q in block),repeat_local=sum(q['repeat_local'] for q in block),fresh_n=fresh_n,fresh_correct=fresh_correct,fresh_agreement=sum(q['fresh_agreement'] for q in block),fresh_pooled=fresh_correct/fresh_n,fresh_macro=np.mean([q['fresh_correct']/q['fresh_n'] for q in block])))
    diff=ref-preds
    dl,dh=np.quantile(boot@diff.mean(0),[.025,.975])
    lo,hi=np.quantile(boot@preds.mean(0),[.025,.975])
    ci.append(dict(condition=cond,task=t,method=m,n=preds.size,score=preds.mean(dtype='d'),score_low=lo,score_high=hi,coarse_minus_method=diff.mean(dtype='d'),delta_low=dl,delta_high=dh,lang_wins=(diff.sum(1)>0).sum(),lang_ties=(diff.sum(1)==0).sum(),lang_losses=(diff.sum(1)<0).sum(),item_wins=(diff>0).sum(),item_losses=(diff<0).sum(),draws=len(boot),sampling_unit='shared_test_id'))
 suffix='' if tuple(conditions)==CONDS else '_subset'
 dump('channel_ci'+suffix,ci);dump('channel_replay'+suffix,rows);dump('channel_fresh'+suffix,duplicates)
 print('Exact replay',sum(r['replayed'] for r in rows),'scored',sum(r['n'] for r in rows),'mappings',len(rows)//2,'elapsed',round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
 flags=sys.argv[1:]
 audit([f for f in flags if f in CONDS] or CONDS,'all' if '--all' in flags else 'sample')
