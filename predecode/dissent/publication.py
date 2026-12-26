"""Recompute all final aggregates and fixed-classifier uncertainty from saved row decisions.
Run on the entire collection without external models or network access.
"""
from summarize import *
LANGS='de es ru fr it pt nl pl tr ar ja zh-CN ko hi he id'.split()
NATIVE='ru zh-CN ja ar ko tr pl hi he id'.split()
NONLATIN='ru zh-CN ja ar ko hi he'.split()
GROUP={'all16':LANGS,'route10':NATIVE,'nonlatin7':NONLATIN}
TASKS=('massive','intents')
ROOT=Path('results')
def avg(rows,k):return float(np.mean([r[k] for r in rows]))
def controls():
 rows=[x for x in records('blind') if x['overlap']==1 and x['cohort']==0]
 for name in ('gw','stable','cks','convex','argo','tuned','goat','ablate'):
  rows.extend(records(name))
 direct=[x for x in records('closed_e5') if x['overlap']==1 and x['cohort']==0]
 if len(direct)==48:rows.extend(direct)
 available={(x['method'],x['language']) for x in rows}
 for x in records('extra512_0'):
  if (x['method'],x['language']) not in available:rows.append(x)
 assert len(set((x['method'],x['language']) for x in rows))==len(rows)
 summary=[];table=[]
 for m in sorted(set(x['method'] for x in rows)):
  group=[x for x in rows if x['method']==m]
  if len(group)<len(LANGS):
   print('incomplete, excluded',m,len(group));continue
  assert set(r['language'] for r in group)==set(LANGS)
  total=sum(x['n'] for x in group)
  summary.append(dict(method=m,n_languages=len(group),queries=2*total,left=sum(x['left'] for x in group),right=sum(x['right'] for x in group),score=avg(group,'score'),nonlatin7=avg([x for x in group if x['language'] in NONLATIN],'score'),minimum=min(x['score'] for x in group),maximum=max(x['score'] for x in group)))
 summary.sort(key=lambda r:r['score'],reverse=True)
 for l in LANGS:
  cells={x['method']:x['score'] for x in rows if x['language']==l}
  table.append({'language':l,**{z['method']:cells[z['method']] for z in summary}})
 dump('controls_all',rows);dump('controls_by_language',table);dump('controls_summary',summary)
 print('Matching controls (cohort 0 shared)',[(x['method'],round(100*x['score'],2)) for x in summary],flush=True)
def domain():
 rows=records('tat')+records('tat_hidden')+records('tat_hidden_e5')+records('tat_hidden_cross')
 methods=sorted(set(x['method'] for x in rows));ls=sorted(set(x['language'] for x in rows));summ=[];tab=[]
 assert len(ls)==20
 for m in methods:
  group=[x for x in rows if x['method']==m]
  if len(group)<20:print('incomplete, excluded',m,len(group));continue
  total=sum(x['n'] for x in group)
  s=[x['score'] for x in group]
  summ.append(dict(method=m,n_languages=len(group),queries=2*total,left=sum(x['left'] for x in group),right=sum(x['right'] for x in group),score=avg(group,'score'),median=float(np.median(s)),pooled=sum(x['left']+x['right'] for x in group)/(2*total),minimum=min(s),maximum=max(s)))
 summ.sort(key=lambda r:r['score'],reverse=True)
 for l in ls:
  rowsl=[x for x in rows if x['language']==l]
  assert len(set((x['n'],x['sha']) for x in rowsl))==1
  tab.append(dict(language=l,n=rowsl[0]['n'],**{x['method']:x['score'] for x in rowsl}))
 dump('tatoeba_summary',summ);dump('tatoeba_by_language',tab);dump('tatoeba_all',rows)
 print('Tatoeba',[(x['method'],round(100*x['score'],2),round(100*x['median'],2)) for x in summ],flush=True)
def splitdata():
 data=[];scores={};baseIDs=None
 have_e5=all((ROOT/'e5'/(l+'.npz')).exists() for l in LANGS)
 have_match=all((ROOT/'e5matched'/(l+'_'+str(r)+'.json')).exists() for r in (1.,.8) for l in LANGS)
 have_head=all((ROOT/'e5head'/(l+'_'+str(r)+'.json')).exists() for r in (1.,.8) for l in LANGS)
 have_latent=all((ROOT/'latent_head'/(l+'_'+str(r)+'.json')).exists() for r in (1.,.8) for l in LANGS)
 print('Local E5', 'included' if have_e5 else 'excluded','standalone E5', 'included' if have_match else 'excluded','E5 readouts', 'included' if have_head else 'excluded',flush=True)
 for r in (1.,.8):
  for l in LANGS:
   key=l+'_'+str(r);p=ROOT/'official'/key
   with np.load(str(p)+'.npz') as raw:
    z=dict(raw)
   J=json.loads(Path(str(p)+'.json').read_text())
   if have_e5 and r==1:
    p5=ROOT/'e5'/l
    with np.load(str(p5)+'.npz') as raw:
     assert np.array_equal(raw['test'],z['test'])
     z.update(dict(raw))
    J+=json.loads(Path(str(p5)+'.json').read_text())
   if have_match:
    p5=ROOT/'e5matched'/key
    with np.load(str(p5)+'.npz') as raw:
     for field in ('training','english','test','massive_truth','intents_truth'):assert np.array_equal(raw[field],z[field])
     assert np.array_equal(raw['fresh'],~(z['dupe_en']|z['dupe_native']))
     z.update(dict(raw))
    J+=json.loads(Path(str(p5)+'.json').read_text())
   if have_head:
    p5=ROOT/'e5head'/key
    with np.load(str(p5)+'.npz') as raw:
     for field in ('training','english','test','massive_truth','intents_truth'):assert np.array_equal(raw[field],z[field])
     assert np.array_equal(raw['fresh'],~(z['dupe_en']|z['dupe_native']))
     for orig,m in [('propagate','head_graph'),('consensus','head_consensus'),('e5_assign','head_assign'),('e5_csls','head_csls'),('oracle','head_oracle')]:
      if orig+'_ids' in z:assert np.array_equal(z[orig+'_ids'],raw[m+'_ids'])
     z.update(dict(raw))
    J+=json.loads(Path(str(p5)+'.json').read_text())
   if have_latent:
    p5=ROOT/'latent_head'/key
    with np.load(str(p5)+'.npz') as raw:
     for field in ('training','english','test','massive_truth','intents_truth'):assert np.array_equal(raw[field],z[field])
     assert np.array_equal(raw['fresh'],~(z['dupe_en']|z['dupe_native']))
     assert np.array_equal(raw['latent_char_ids'],raw['latent_head_ids'])
     z.update(dict(raw))
    J+=json.loads(Path(str(p5)+'.json').read_text())
   if baseIDs is None:baseIDs=z['test']
   assert np.array_equal(baseIDs,z['test'])
   X=z['training'];Y=z['english'];shared=np.isin(X,Y)
   assert shared.sum()==3*round(512*r)
   fresh=~(z['dupe_en']|z['dupe_native']);seen=~fresh
   for rec in J:
    task=rec['task'];name=rec['method']
    y=z[task+'_truth'];pred=z[task+'_'+name]
    ok=y==pred;assert len(y)==2974 and ok.sum()==rec['count']
    assert float(ok.mean())==rec['score'] and rec['fresh_n']==fresh.sum() and float(ok[fresh].mean())==rec['fresh_score']
    b=float(np.mean([ok[y==c].mean() for c in np.unique(y)]))
    fields=dict(overlap=r,task=task,language=l,method=name,classes=len(z[task+'_classes']),observed=int(len(np.unique(y))),n=len(y),count=int(ok.sum()),score=float(ok.mean()),balanced=b,dupe_native=int(z['dupe_native'].sum()),dupe_en=int(z['dupe_en'].sum()),fresh_n=int(fresh.sum()),fresh_count=int(ok[fresh].sum()),fresh_score=float(ok[fresh].mean()),seen_n=int(seen.sum()),seen_count=int(ok[seen].sum()),seen_score=float(ok[seen].mean()) if seen.any() else None)
    if name in ('propagate','consensus','seed_opt','shuffled','e5_nn','e5_assign','e5_csls','latent_char','latent_head'):
     v=z[name+'_ids'];assert len(v)==len(X)
     fields.update(match_correct=int((v==X).sum()),match_shared=int(shared.sum()),match_score=float((v==X).sum()/shared.sum()),distinct_pred_ids=len(np.unique(v)))
    data.append(fields);scores[(r,task,name,l)]=ok
 dump('official_details',data)
 return data,scores
def draws(n):
 # Paired ID bootstrap. Reuse English query draws across target languages.
 rng=np.random.default_rng(21675);out=np.empty((4096,n),dtype='float32')
 for i in range(len(out)):out[i]=np.bincount(rng.integers(n,size=n),minlength=n)
 return out/n
def official():
 data,scores=splitdata()
 w=draws(2974);tables=[];CIs=[];perlang=[];dupes=[]
 for tag,group in GROUP.items():
  for r in (1.,.8):
   for task in TASKS:
    A=[x for x in data if x['overlap']==r and x['task']==task and x['language'] in group]
    names=sorted(set(x['method'] for x in A if all((r,task,x['method'],l) in scores for l in group)))
    if tag=='all16':
     for l in group:
      local=[x for x in A if x['language']==l]
      row=dict(language=l,task=task,overlap=r)
      row.update({x['method']:x['score'] for x in local})
      perlang.append(row)
      if task=='massive':
       dupes.append({k:local[0][k] for k in ('language','overlap','dupe_native','dupe_en','seen_n','fresh_n')})
    means={};xmat={}
    for name in names:
     g=[x for x in A if x['method']==name];assert len(g)==len(group)
     vals={k:sum(x[k] for x in g) for k in ('n','count','dupe_native','dupe_en','fresh_n','fresh_count','seen_n','seen_count')}
     fields=dict(group=tag,overlap=r,task=task,method=name,n_lang=len(g),**vals,score=avg(g,'score'),balanced=avg(g,'balanced'),fresh_macro=avg(g,'fresh_score'),fresh_pooled=vals['fresh_count']/vals['fresh_n'],seen_macro=avg(g,'seen_score'),seen_pooled=vals['seen_count']/vals['seen_n'])
     if all('match_score' in x for x in g):fields.update(match_score=avg(g,'match_score'),match_correct=sum(x['match_correct'] for x in g),match_shared=sum(x['match_shared'] for x in g))
     tables.append(fields);means[name]=round(fields['score']*100,2)
     xmat[name]=np.stack([scores[(r,task,name,l)] for l in group]).astype('float32')
    print(tag,r,task,means,flush=True)
    for base in ('propagate','consensus','e5_assign','head_assign','head_graph','head_consensus','latent_char','latent_head'):
     if base not in names:continue
     comp=[m for m in names if m!=base]
     d=np.stack([xmat[base]-xmat[m] for m in comp])
     D=w@d.mean(1).T
     for i,control in enumerate(comp):
      lo,hi=np.quantile(D[:,i],[.025,.975])
      lang=d[i].sum(1)
      CIs.append(dict(group=tag,overlap=r,task=task,method=base,control=control,draws=len(w),unique_queries=w.shape[1],languages=len(group),lang_wins=int((lang>0).sum()),lang_ties=int((lang==0).sum()),query_wins=int((d[i]>0).sum()),query_losses=int((d[i]<0).sum()),delta=float(d[i].sum(dtype='float64')/d[i].size),low=float(lo),high=float(hi)))
 dump('official_summary',tables);dump('official_ci',CIs);dump('official_by_language',perlang);dump('official_duplicates',dupes)
if __name__=='__main__':
 flags=sys.argv[1:] or ['official','controls','domain']
 if 'controls' in flags:controls()
 if 'domain' in flags:domain()
 if 'official' in flags:official()
