"""Fresh E5 subspace test. The complete matching data are plain serialized matrices."""
from channel_shift import TAT,DEV,HELD,c,D,Solver,zscore,dump,LANGMAP
from channel_codec import CODEC,group,NEW,infer,graph_accept,encode,decode
from channel_pooled import read_text,LANGS,sentences,select_rows,canon
from channel_reorient import orient as ritz
import moment_order
from pathlib import Path
from collections import defaultdict
import numpy as np
import csv,time,sys,json,hashlib
LANGUAGES=list(NEW)+DEV+HELD
PACKETS=Path('results/channel_packets');OUT=Path('results/channel_boundary')
for folder in [PACKETS,OUT]:folder.mkdir(exist_ok=True,parents=True)
MAIN=('moment3','old_ratios','old_pair','ritz3','length3','mid','moment2','moment4','first2','last2')
SUB=('moment3','old_ratios','old_pair')
FORMAT={'main':'f16','strict':'f16','validation':'f16','float':'f32'}
def strings(text,ids):return {s for j in ids for s in text[j]}
def mail(K,full):
 return {name:np.frombuffer(encode(K,name),dtype='u1') for name in (['f16','f32'] if full else ['f16'])}
def save(file,**kwargs):
 if file.exists():
  with np.load(file) as old:
   assert set(old.files)==set(kwargs)
   for k,v in kwargs.items():assert np.array_equal(old[k],v),(file,k)
 else:np.savez_compressed(file,**kwargs)
def digest(buf):return hashlib.sha256(buf).hexdigest()
def new_source(e,split,blocked,forbidden):
 parts=['en_train','en_extra'] if split=='train' else ['en_validation']
 x=np.vstack([e[name] for name in parts])
 ids=np.concatenate([e[name+'_ids'] for name in parts])
 assert len(ids)==len(set(ids)) and not forbidden.intersection(ids)
 words=read_text('en',split)
 seen=set();keep=[]
 for j,i in enumerate(ids):
  s=canon(words[int(i)])
  if not s or s in seen or s in blocked:continue
  keep.append(j);seen.add(s)
  if len(keep)==1536:break
 assert len(keep)==len(seen) and len(keep)>384
 samples=x[keep].copy()
 fields=mail(c.corr(samples),split=='train')
 save(PACKETS/f'en_{split}.npz',rows=ids[keep],**fields)
 print('source',split,len(keep),{k:digest(v) for k,v in fields.items()},flush=True)
 return ids[keep],seen
def build():
 with np.load(TAT/'tatoeba_e5.npz') as tat:
  text,labels,rows,emb=sentences(json.loads((TAT/'tatoeba_e5.json').read_text()),tat)
 prior={};names={};local={};old_en=None
 for l in LANGUAGES:
  code=LANGMAP.get(l,l);indexes=np.flatnonzero(labels==code)
  assert np.array_equal(rows[indexes],np.arange(len(indexes)))
  with np.load(CODEC/(l+'_0.npz')) as z:
   prior[l]=indexes[z['target']]
   if old_en is None:old_en=z['training']
   assert np.array_equal(old_en,z['training'])
  assert len(set(prior[l]))==512
  names[l]=strings(text,prior[l])
  local[l]=np.setdiff1d(indexes,prior[l])
 old=set.union(*names.values())
 english=read_text('en','train')
 english_old={canon(english[int(i)]) for i in old_en}
 with np.load('../data/e5/massive_e5.npz') as e:
  assert np.array_equal(old_en,e['en_dose_ids'])
  train,training=new_source(e,'train',old|english_old,set(old_en))
  val,validation=new_source(e,'validation',old|english_old|training,set(old_en)|set(train))
 assert not training&validation and not (training|validation)&(old|english_old)
 command=training|validation|english_old
 for l in LANGS:
  tr=read_text(l,'train')
  command.update(canon(tr[int(i)]) for i in np.r_[old_en,train])
 reports=[];strict_seen=set();others={}
 for j,l in enumerate(LANGUAGES):
  order=np.random.default_rng(571147+41*j).permutation(local[l])
  pi=np.random.default_rng(621029+53*j).permutation(D)
  sets=dict(main=select_rows(order,text,command|names[l],True),
            strict=select_rows(order,text,command|old|strict_seen,True))
  # Both subsets begin with the same unused candidate rows.
  for case,ix in sets.items():
   words=strings(text,ix)
   assert not words&command and not words&names[l] and not set(ix)&set(prior[l])
   if case=='strict':
    assert not words&(old|strict_seen)
    strict_seen.update(words)
   else:others[l]=words
   meta=dict(language=l,cohort=case,group=group(l),remaining=len(order),n=len(ix),adequate=int(len(ix)>=400),
             source_train=len(train),source_val=len(val),old_source_spellings=len((training|validation)&english_old),
             old_source_ids=len((set(train)|set(val))&set(old_en)),command_spelling_hits=len(words&command),
             old_rows=len(set(ix)&set(prior[l])),old_local_spellings=len(words&names[l]),old_all_spellings=len(words&old),
             duplicate_spellings=2*len(ix)-len(words))
   if len(ix)>=2:
    fields=mail(c.corr(emb[ix][:,pi].copy()),case=='main')
    save(PACKETS/f'{l}_{case}.npz',rows=rows[ix],permutation=pi,old_rows=rows[prior[l]],**fields)
    meta['sha']=digest(fields['f16'])
   else:meta['sha']=''
   reports.append(meta)
 for record in reports:
  l=record['language'];other_names=set.union(*(v for k,v in others.items() if k!=l))
  record['concurrent_spellings']=len(others[l]&other_names) if record['cohort']=='main' else 0
  print('target',l,record['cohort'],record['n'],record['old_all_spellings'],record['concurrent_spellings'],flush=True)
 dump('channel_boundary_splits',reports)
def eig(K):
 v,U=np.linalg.eigh(K.astype('d'))
 # Fix signs before defining continuous rotations. Absolute features do not care.
 U*=np.where(U[np.abs(U).argmax(0),np.arange(D)]<0,-1.,1.)[None,:]
 return v,U
def frames(K,full):
 e,U=eig(K)
 m,g=moment_order.orient(U[:,:3])
 f=dict(moment3=moment_order.relative_features(m),old_ratios=moment_order.relative_features(U[:,:3]),
        old_pair=np.stack([zscore(abs(U[:,i])) for i in (1,2)]))
 diagnostics=dict(lambda1=e[0],lambda2=e[1],lambda3=e[2],lambda4=e[3],lambda5=e[4],gap23=e[2]-e[1],gap34=e[3]-e[2],gap45=e[4]-e[3],moment_gap=g[1]-g[0],one_projection=np.linalg.norm(U[:,:3].sum(0))/np.sqrt(D))
 if full:
  f['ritz3']=moment_order.relative_features(ritz(K.astype('d'),U[:,:3],3,'ritz'))
  f['length3']=zscore(np.linalg.norm(U[:,:3],axis=1))[None,:]
  f['mid']=None
  for k in (2,4):f['moment'+str(k)]=moment_order.relative_features(moment_order.orient(U[:,:k])[0])
  f['first2']=f['moment4'][:2];f['last2']=f['moment4'][1:]
 return f,diagnostics
def result(s,x,y):
 if x is None:return s.prior(0.)
 if x.shape[0]==2:return infer(s,x,y)
 return s.prior((-16./len(x))*np.sum((x[:,:,None]-y[:,None,:])**2,axis=0))
def match(left,right,codec,methods):
 K,H=decode(left,codec,D),decode(right,codec,D)
 full='moment4' in methods
 f,a=frames(K,full);g,b=frames(H,full)
 s=Solver(K,H)
 maps={m:result(s,f[m],g[m]) for m in methods}
 diagnostics={m:graph_accept(s.A,s.B,v) for m,v in maps.items()}
 return maps,diagnostics,a,b
def inputs(l,name):
 src='validation' if name=='validation' else 'train'
 tag='strict' if name=='strict' else 'main'
 with np.load(PACKETS/f'en_{src}.npz') as raw,np.load(PACKETS/f'{l}_{tag}.npz') as z:
  return raw[FORMAT[name]].tobytes(),z[FORMAT[name]].tobytes(),z['permutation'],len(raw['rows']),len(z['rows'])
def one(l,name):
 out=OUT/f'{l}_{name}.npz'
 if out.exists():return
 left,right,p,nx,ny=inputs(l,name)
 start=time.process_time()
 methods=MAIN if name=='main' else ('moment3','old_ratios') if name=='float' else SUB
 maps,diag,a,b=match(left,right,FORMAT[name],methods)
 # Access to ground truth only below.
 hits={m:int(sum(p[v]==np.arange(D))) for m,v in maps.items()}
 rec=dict(source_n=nx,target_n=ny,permutation=p,metrics=json.dumps(diag),left_sha=digest(left),right_sha=digest(right),
          source=json.dumps(a),target=json.dumps(b))
 for m,pi in maps.items():rec['map_'+m]=pi.astype('int16')
 save(out,**rec)
 print(l,name,ny,round(time.process_time()-start,1),hits,flush=True)
def aggregate():
 rows=[];g=defaultdict(list);summary=[];ci=[]
 for l in LANGUAGES:
  for name in FORMAT:
   file=OUT/f'{l}_{name}.npz'
   if not file.exists():continue
   with np.load(file) as raw:z=dict(raw)
   left,right,p,nx,ny=inputs(l,name)
   assert digest(left)==str(z['left_sha']) and digest(right)==str(z['right_sha'])
   assert np.array_equal(p,z['permutation'])
   for m,(accepted,fit) in json.loads(str(z['metrics'])).items():
    pi=z['map_'+m];assert np.array_equal(np.sort(pi),np.arange(D))
    hit=int(np.sum(p[pi]==np.arange(D)))
    row=dict(language=l,group=group(l),cohort=name,format=FORMAT[name],method=m,source_n=nx,target_n=ny,hits=hit,channels=D,
         exact=int(hit==D),accepted=int(accepted),accepted_wrong=int(accepted and hit!=D),cos=fit,bytes_per_matrix=len(left))
    row.update({'target_'+k:v for k,v in json.loads(str(z['target'])).items()})
    rows.append(row)
    for tag in [group(l),'all','adequate' if ny>=400 else 'small']:
     g[name,tag,m].append(row)
 for (name,tag,m),pool in g.items():
  n=len(pool);hits=sum(r['hits'] for r in pool);exact=sum(r['exact'] for r in pool)
  accepted=sum(r['accepted'] for r in pool);wrong=sum(r['accepted_wrong'] for r in pool)
  summary.append(dict(cohort=name,group=tag,method=m,maps=n,hits=hits,channels=n*D,rate=hits/(n*D),exact=exact,accepted=accepted,accepted_wrong=wrong,rejected_correct=exact-accepted+wrong))
  if tag in ('all','adequate'):print(name,tag,m,hits,n*D,exact,accepted,wrong,flush=True)
  if tag in ('all','adequate') and m=='moment3':
   for cmp in ['old_ratios','old_pair']:
    if (name,tag,cmp) not in g:continue
    reference=g[name,tag,cmp]
    assert [r['language'] for r in pool]==[r['language'] for r in reference]
    diff=np.array([r['hits']-u['hits'] for r,u in zip(pool,reference)])/384
    b=np.random.default_rng(41039).choice(diff,(10000,len(diff))).mean(1)
    lo,hi=np.quantile(b,[.025,.975])
    ci.append(dict(cohort=name,group=tag,comparison=cmp,languages=len(diff),difference=diff.mean(),lower=lo,upper=hi))
 dump('channel_boundary_rows',rows);dump('channel_boundary_summary',summary);dump('channel_boundary_ci',ci)
if __name__=='__main__':
 flags=sys.argv[1:] or ['build','run','aggregate']
 if 'build' in flags:build()
 if 'run' in flags:
  for name in FORMAT:
   for l in LANGUAGES:
    if (PACKETS/f'{l}_{"strict" if name=="strict" else "main"}.npz').exists():one(l,name)
 if 'aggregate' in flags:aggregate()
