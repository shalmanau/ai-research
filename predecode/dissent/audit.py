"""Recompute checks from individual row decisions and run additional perturbation tests."""
from official import *
from summarize import dump
from scipy.stats import rankdata
import unicodedata as ud
NATIVE='ru zh-CN ja ar ko tr pl hi he id'.split()
NONLATIN='ru zh-CN ja ar ko hi he'.split()
ROUTES=Path('../results/routes')
TRAIN=Path('results/official')
def rename(raw,offset,rng):
 words={c for s in raw for c in s.lower() if re.match(r'\w',c)}
 keys=rng.permutation(len(words))
 assert len(words)<8192
 mapping={c:chr(offset+int(ix)) for c,ix in zip(sorted(words),keys)}
 assert all(re.match(r'\w',v) for v in mapping.values())
 return [''.join(mapping.get(c,c) for c in s.lower()) for s in raw]
def strip(s):
 return ''.join(' ' if ('LATIN' in ud.name(c,'') or c.isdigit()) else c for c in s)
def checkgraphs():
 rng=np.random.default_rng(21675)
 rows=[]
 for l in LANGS:
  X,Y,u,v=datasets(l,0,1.0);n=len(u)
  G,L=features(X);H,M=features(Y)
  A=rename(X,0x4e00,rng);B=rename(Y,0x6e00,rng)
  assert not ({c for s in A for c in s if re.match(r'\w',c)}&{c for s in B for c in s if re.match(r'\w',c)})
  K,R=features(A);W,T=features(B)
  for a,b in [(K,G),(R,L),(W,H),(T,M)]:assert np.array_equal(a,b)
  a=rng.permutation(n);b=rng.permutation(n)
  Z=blind(K[np.ix_(a,a)],W[np.ix_(b,b)],R[a],T[b])
  Z=Z[np.ix_(a.argsort(),b.argsort())]
  p=Z.argmax(1);q=Z.argmax(0)
  r=np.load('results/blind/'+l+'_0_1.0.npz')
  po=r['propagate_left'];qo=r['propagate_right']
  assert np.array_equal(u,r['source']) and np.array_equal(v,r['target'])
  def score(i,j):return float(((v[i]==u).sum()+(u[j]==v).sum())/(2*n))
  report=dict(language=l,n=n,disjoint_alphabets=True,graphs_exactly_unchanged=True,original=score(po,qo),reordered=score(p,q),winner_agreement=((po==p).sum()+(qo==q).sum())/(2*n))
  if l in NONLATIN:
   Z=[strip(s) for s in X];D,J=features(Z)
   P=blind(D,H,J,M)
   report.update(trimmed_n=sum(x!=y for x,y in zip(X,Z)),trimmed_blank=sum(not re.search(r'\w',x) for x in Z),trimmed=score(P.argmax(1),P.argmax(0)))
  rows.append(report);print('invariance',report,flush=True)
 dump('audit_graph',rows)
def auc(y,s):
 p=y.sum();n=len(y)-p
 if n*p==0:return None
 return float((rankdata(s)[y].sum()-p*(p+1)/2)/(n*p))
def closed():
 rng=np.random.default_rng(9539);rows=[]
 for ratio in (1.,.8):
  for l in LANGS:
   for i in range(3):
    key=l+'_'+str(i)+'_'+str(ratio)
    z=np.load('results/blind/'+key+'.npz');u=z['source'];v=z['target']
    n=int(round(512*ratio));assert np.isin(u,v).sum()==n
    vals=json.loads(Path('results/blind/'+key+'.json').read_text())
    for method in vals:
     m=method['method'];p=z[m+'_left'];q=z[m+'_right']
     assert int((u==v[p]).sum())==method['left'] and int((v==u[q]).sum())==method['right'] and n==method['n']
     assert method['score']==(method['left']+method['right'])/(2*n)
    p=z['propagate_left'];q=z['propagate_right'];k=z['propagate_conf1'];h=z['propagate_conf2']
    s=np.isin(u,v);t=np.isin(v,u)
    # Independent random permutations of ID tags only. No change to graph inputs.
    V=rng.permuted(np.broadcast_to(v,(256,len(v))),axis=1)
    null=(np.sum(u==V[:,p])+np.sum(u[q]==V))/(256*2*n)
    rows.append(dict(language=l,cohort=i,overlap=ratio,n=n,null=null,diagonal=(u==v).sum()/n,score=((u==v[p]).sum()+(v==u[q]).sum())/(2*n),left_presence_auc=auc(s,k),right_presence_auc=auc(t,h),left_correct_auc=auc(u==v[p],k),right_correct_auc=auc(v==u[q],h),missing_left=int((~s).sum()),missing_right=int((~t).sum())))
 dump('audit_closed',rows)
 for r in (1.,.8):
  print('closed',r,{k:np.mean([z[k] for z in rows if z['overlap']==r and z[k] is not None]) for k in ('null','diagonal','score','left_correct_auc','right_correct_auc')+(() if r==1 else ('left_presence_auc','right_presence_auc'))},flush=True)
def officialaudit():
 rows=[]
 for r in (1.,.8):
  common=int(round(512*r))
  for l in LANGS:
   stem=l+'_'+str(r);D=np.load(TRAIN/(stem+'.npz'));test=D['test']
   u=D['training'];v=D['english']
   assert len(set(test))==len(test)==2974 and len(set(u))==len(set(v))==1536 and len(set(u)&set(v))==3*common
   assert not (set(test)&(set(u)|set(v)))
   assert ('consensus_ids' in D.files)==(l in NATIVE)
   tr=dict();te=dict();seen=dict()
   for code,ids in [(l,u),('en',v)]:
    X=read('massive',code,'train');Y=read('massive',code,'test')
    tr[code]={int(a['id']):a['text'] for a in X};te[code]={int(a['id']):a['text'] for a in Y}
    assert len(tr[code])==len(X)==11514 and len(te[code])==len(Y)==2974
    local=lambda s:' '.join(s.casefold().split())
    known={local(tr[code][a]) for a in ids}
    seen[code]=np.array([local(te[code][a]) in known for a in test])
    assert np.array_equal(seen[code],D['dupe_en' if code=='en' else 'dupe_native'])
   assert label_rows(l,'massive','train')==label_rows('en','massive','train')
   for task in ('massive','intents'):
    expected=label_rows(l,task,'test');assert expected==label_rows('en',task,'test')
    assert list(D[task+'_classes'][D[task+'_truth']])==[expected[k] for k in test]
   fresh=~(seen[l]|seen['en'])
   for i in range(3):
    x,y,a,b=trainpair(l,i,r);sl=slice(512*i,512*i+512)
    pred=D['propagate_ids'][sl];seed=D['seed_opt_ids'][sl]
    assert np.array_equal(a,u[sl]) and np.array_equal(b,v[sl])
    assert x==[tr[l][z] for z in a] and y==[tr['en'][z] for z in b]
    D0=np.load(TRAIN/(stem+'_'+str(i)+'.npz'))
    for k,target in [('pred',pred),('seed',seed),('source',a),('target',b)]:assert np.array_equal(D0[k],target)
    assert np.isin(pred,b).all() and np.isin(seed,b).all()
    if l in NATIVE:
     C=np.load(ROUTES/(l+'_'+str(i)+'_'+str(r)+'.npz'));P=C['P']
     assert np.array_equal(C['source'],a) and np.array_equal(C['target'],b)
     assert np.isfinite(P).all() and np.min(P)>=0 and np.allclose(P.sum(1),1)
     assert np.array_equal(C['pred_ids'],b[P.argmax(1)]) and np.array_equal(C['pred_ids'],D['consensus_ids'][sl])
   records=json.loads((TRAIN/(stem+'.json')).read_text())
   for z in records:
    task=z['task'];name=z['method'];y=D[task+'_truth'];ok=(D[task+'_'+name]==y)
    assert len(y)==z['n'] and z['count']==ok.sum() and z['score']==ok.mean()
    assert z['fresh_n']==fresh.sum() and z['fresh_score']==ok[fresh].mean()
    assert z['native_dupe']==seen[l].sum() and z['english_dupe']==seen['en'].sum()
   rows.append(dict(language=l,overlap=r,train=len(u),shared=3*common,test=len(test),train_test_ids_shared=0,dupe_native=int(seen[l].sum()),dupe_en=int(seen['en'].sum()),dupe_both=int((seen[l]&seen['en']).sum()),fresh=int(fresh.sum()),fresh_unique_text=len(set(te[l][k].casefold().strip() for k in test[fresh])),route_argmax_total=1536 if l in NATIVE else 0,verified_test_decisions=2974*len(records)))
 dump('audit_official',rows)
 print('official',len(rows),'cells',sum(z['verified_test_decisions'] for z in rows),'test predictions, consensus argmax',sum(z['route_argmax_total'] for z in rows),flush=True)
if __name__=='__main__':
 flags=sys.argv[1:] or ['closed','official','graph']
 if 'closed' in flags:closed()
 if 'official' in flags:officialaudit()
 if 'graph' in flags:checkgraphs()
