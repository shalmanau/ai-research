"""Audit an adapter run from saved IDs, row-level errors, choices and model parameters."""
from pathlib import Path
import numpy as np
import csv,gzip,json,hashlib
import re
ROOT=Path('results/affine_adapter')
LANGS='de es ru fr it pt nl pl tr ar ja zh-CN ko hi he id'.split()
METHODS=('stale','fp32','fp16_nearest','fp16_constant','fp16_measured','fp16_actual','int8_nearest','int8_constant','int8_measured','int8_actual')
def read(p):
 with np.load(ROOT/(p+'.npz')) as z:return dict(z)
def equal(a,b):
 assert np.array_equal(a,b)
def table(l,sp):
 return {int(row['id']):row for row in map(json.loads,gzip.open(f'data/intents-{l}-{sp}.json.gz','rt'))}
def spelling(x):
 return ' '.join(re.sub('[^0-9A-Za-z_]+',' ',x.lower()).split())
def norm(y):
 return y/np.linalg.norm(y,axis=1)[:,None]
def write(name,items):
 with (ROOT.parent/('affine_adapter_'+name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def bootstrap(test,against,mask,weights):
 d=(test.astype('d')-against).sum(0)
 dmask=((test.astype('d')-against)*mask).sum(0)
 num=mask.sum(0).astype('d')
 assert np.isclose(dmask.sum(),(test[mask].astype('d')-against[mask]).sum())
 samples=(weights@dmask)/(weights@num)
 return np.quantile(samples,[.025,.975])
def run():
 cfg=read('fit');names=cfg['names'].tolist()
 tr=table('en','train');va=table('en','validation');te=table('en','test')
 ids=cfg['ids'];y=cfg['y'];val=cfg['valid']
 assert len(set(ids))==1536 and len(set(val))==2033 and not set(ids)&set(val)
 assert names==sorted(set(r['label'] for r in tr.values())) and len(names)==60
 labels=lambda pool,ii:np.array([names.index(pool[k]['label']) for k in ii])
 equal(y,labels(tr,ids));equal(cfg['vy'],labels(va,val))
 assert set(names)-set(cfg['names'][y])=={'cooking_query'}
 assert min(np.bincount(y,minlength=60)[np.unique(y)])>=2
 def clean(tag):
  return {int(row['id']):' '.join(re.findall(r'\w+',row['text'].lower())) for row in map(json.loads,gzip.open(f'data/massive-en-{tag}.json.gz','rt'))}
 a,b,c=map(clean,['train','validation','test'])
 bank=set(a[j] for j in ids)
 assert cfg['duplicates']==len(ids)-len(bank)
 equal(cfg['vdup'],[b[j] in bank for j in val])
 x=cfg['old'].astype('d');fresh=cfg['fresh'].astype('d')
 assert hashlib.sha256(x.tobytes()).hexdigest()==cfg['x_sha']
 assert np.allclose(np.linalg.norm(x,axis=1),1) and np.allclose(np.linalg.norm(fresh,axis=1),1)
 vv=cfg['vy'];hold=~cfg['vdup']
 trials=[];langRows=[];audit=[];preds=[];queries=[]
 for k in ('post','terminal'):
  score=cfg[k+'_pred']==vv[None,:]
  equal(cfg[k+'_correct'],score.sum(1))
  assert np.argmax(score.sum(1))==int(cfg[k+'_best'])
  for i in range(8):
   trials.append(dict(model=k,temperature_inverse=int(cfg[k+'_temp_inverse'][i]),steps=int(cfg[k+'_iteration'][i]),
                      loss=float(cfg[k+'_loss'][i]),n=len(vv),correct=int(score[i].sum()),unseen=int(hold.sum()),
                      unseen_correct=int(score[i,hold].sum()),chosen=int(i==int(cfg[k+'_best']))))
  j=int(cfg[k+'_best'])
  if k=='terminal':
   A=np.exp(cfg[k+'_post'][j].astype('d'));C=cfg[k+'_bias'][j].astype('d')
   equal(cfg['terminal_a'],(cfg['g']*A).astype('f'))
   equal(cfg['terminal_c'],(cfg['b']*A+C*4.75).astype('f'))
  else:
   equal(cfg['post_a'],np.exp(cfg[k+'_post'][j].astype('d')));equal(cfg['post_c'],cfg[k+'_bias'][j])
 write('training',trials)
 print('Validation nearest old',int(np.sum(cfg['baseline']==vv)),'duplicated gallery',int(cfg['duplicates']),'validation shared',sum(cfg['vdup']),flush=True)
 for lang in LANGS:
  rec=read(lang);ix=rec['ids']
  assert len(set(ix))==2974 and not ((set(ids)|set(val))&set(ix))
  equal(rec['canonical'],[c[j] in bank for j in ix])
  equal(rec['truth'],labels(table(lang,'test'),ix))
  if queries:equal(ix,queries[0]);equal(rec['truth'],preds[0]['truth'])
  queries.append(ix);preds.append(rec)
  base=rec['terminal_nearest']
  assert np.all((base>=0)&(base<1536)) and np.all(base!=rec['second']) and np.all(rec['margin']>=0.)
  for name in METHODS:
   masked=rec[name+'_id'];mae=rec[name+'_mae'];mx=rec[name+'_max'];regret=rec[name+'_regret']
   assert np.all((masked>=0)&(masked<1536))
   assert np.all((masked==base)|(rec['margin']<=2*mx))
   assert np.all((mx>=mae)&(mae>=0.))
   assert np.all((regret>=0.)&(regret<=2*mx+1.e-13))
   assert np.all((masked==base)|(regret+1.e-13>=rec['margin']))
   assert np.all(regret[masked==base]==0.)
   equal(rec[name+'_bank_l2'],preds[0][name+'_bank_l2'])
   if name=='stale':assert np.allclose(rec[name+'_bank_l2'],np.linalg.norm(x-fresh,axis=1))
   audit.append(dict(lang=lang,method=name,n=len(base),match=int((masked==base).sum()),
                    by_bound=int((rec['margin']>2*mx).sum()),mean_dot_error=float(mae.mean()),max_dot_error=float(mx.max()),
                    mean_regret=float(regret.mean()),max_regret=float(regret.max())))
 write('audit',audit)
 cat=lambda k:np.stack([r[k] for r in preds])
 gold=cat('truth')
 exact=cat('terminal_nearest');fresh_correct=y[exact]==gold
 maps={}
 for name in ('old','center','post','terminal'):
  maps[name+'_nearest']=y[cat(name+'_nearest')]==gold
  maps[name+'_prototype']=cat(name+'_prototype')==gold
 maps['head']=cat('head')==gold
 for name in METHODS:
  maps[name+'_same']=cat(name+'_id')==exact
  maps[name+'_correct']=y[cat(name+'_id')]==gold
 summary=[]
 for name,m in maps.items():
  for i,lang in enumerate(LANGS):
   langRows.append(dict(lang=lang,metric=name,n=m.shape[1],correct=int(m[i].sum())))
  seen=cat('canonical')
  for subset,parts in [('all',np.ones_like(gold,bool)),('unseen',~seen)]:
   summary.append(dict(metric=name,subset=subset,n=int(parts.sum()),correct=int(m[parts].sum()),rate=float(m[parts].mean())))
 write('by_language',langRows);write('summary',summary)
 rng=np.random.default_rng(535143)
 weights=np.array([np.bincount(rng.integers(len(ix),size=len(ix)),minlength=len(ix)) for j in range(2000)],dtype='d')
 ci=[]
 for name,base in [('terminal_nearest','old_nearest'),('post_nearest','old_nearest'),('terminal_nearest','post_nearest'),
                   ('terminal_prototype','old_prototype'),('terminal_prototype','post_prototype'),('terminal_nearest','head'),
                   ('fp32_same','stale_same'),('fp16_measured_same','fp16_nearest_same'),('int8_measured_same','int8_nearest_same'),
                   ('int8_measured_same','int8_constant_same'),('int8_actual_same','int8_measured_same'),
                   ('int8_measured_correct','terminal_nearest')]:
  u,v=maps[name],maps[base]
  for part,m in [('all',np.ones_like(gold,bool)),('unseen',~seen)]:
   low,high=bootstrap(u,v,m,weights)
   ci.append(dict(metric=name,reference=base,subset=part,n=int(m.sum()),delta=float(u[m].mean()-v[m].mean()),lower=float(low),upper=float(high)))
 write('bootstrap',ci)
 descent=[]
 for name in METHODS:
  d=preds[0][name+'_bank_l2'];cert=cat('margin')>2*cat(name+'_max')
  descent.append(dict(method=name,n=exact.size,match=int(maps[name+'_same'].sum()),by_bound=int(cert.sum()),
                     mean_input_l2=float(d.mean()),max_input_l2=float(d.max()),mean_dot_error=float(cat(name+'_mae').mean()),
                     max_dot_error=float(cat(name+'_max').max()),mean_regret=float(cat(name+'_regret').mean()),max_regret=float(cat(name+'_regret').max())))
 write('migration',descent)
 print('Checked',len(trials),'fits,',gold.size,'test cases and',len(METHODS)*gold.size,'gallery updates. Canonical duplicates',int(seen[0].sum()))
if __name__=='__main__':run()
