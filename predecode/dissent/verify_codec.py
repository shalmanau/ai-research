"""Offline cross-checks of every reported transmission and rejection count."""
from verify_spectrum import data,table,equal,check,C,ROOT
from collections import defaultdict
import json,sys,numpy as np
from hashlib import sha256
SIX='tha ell vie ukr bel pes'.split()
DEV=['ru','ko']
HELD='de es fr it pt tr ar ja zh-CN hi he id'.split()
SIZE={'f32':295680,'f16':147840,'f16_psd':147840,'chol16':147840,'root16':147840,
      'raw8':73538,'mu8':73538,'chol8':74306,'root8':74306,'chol_mu8':74306,'root_mu8':74306,
      'eig2_i8':74314,'eig3_i8':74702,'eig3_f16':75848}
CONTROLS=['joint_shuffle','independent_shuffle','swap_numerators','swap_both']
REPEATS=['f16','chol16','chol_mu8','eig3_i8']
def recount():
 rows=table('codec_rows','language','trial','method')
 info=table('codec_mechanism','language','trial','method')
 totals=table('codec_summary','group','method')
 averages=table('codec_mean','group','method')
 assert len(rows)==len(info)==432 and len(totals)==len(averages)==76
 pool=defaultdict(list);common={}
 for l in SIX+DEV+HELD:
  group='external6' if l in SIX else 'dev2' if l in DEV else 'held12'
  base=data('channel_codec/'+l+'_0.npz')
  ref=data('channel_external/'+l+'.npz' if l in SIX else 'channel_shift/'+l+'_tat.npz')
  equal(base['permutation'],ref['permutation'])
  equal(base['map_f32'],ref['map_F32_ratios' if l in SIX else 'map_proposed'])
  equal(base['map_swap_both'],base['map_f32'])
  if l in SIX:equal(base['map_f16'],ref['map_F16_ratios'])
  for j in range(4 if l in SIX else 1):
   z=data('channel_codec/'+l+'_'+str(j)+'.npz')
   assert str(z['language'])==l and int(z['trial'])==j
   for k in ['target','training']:equal(z[k],base[k])
   p=z['permutation']
   if j:equal(p,np.random.default_rng(907843+173*SIX.index(l)+j).permutation(384))
   equal(np.sort(p),C)
   decisions=json.loads(str(z['metrics']))
   transport=json.loads(str(z['transport']))
   assert set(transport)==set(decisions)==set(REPEATS if j else list(SIZE)+CONTROLS)
   for name,(accepted,fit) in decisions.items():
    orig='f32' if name in CONTROLS else name
    a,b=transport[name]['source'],transport[name]['target']
    assert a['payload']==b['payload']==SIZE[orig]
    if orig not in common:common[orig]=a['sha']
    assert common[orig]==a['sha']
    if name in CONTROLS:assert transport[name]==transport['f32']
    rec=rows[l,str(j),name];detail=info[l,str(j),name]
    assert rec['group']==detail['group']==group
    for side,values in [('source_',a),('target_',b)]:
     assert detail[side+'sha']==values['sha']
     check(detail,**{side+key:x for key,x in values.items() if key!='sha'})
    pi=z['map_'+name];equal(np.sort(pi),C)
    n=int(np.sum(pi==np.argsort(p)))
    check(rec,hits=n,channels=384,exact=int(n==384),accepted=int(accepted),cos=fit,bytes_per_matrix=SIZE[orig],bytes_for_pair=2*SIZE[orig])
    for g in (['fresh18'] if j else ['all20',group]):pool[g,name].append((n,int(accepted),detail))
 for key,vals in pool.items():
  g,method=key;row=totals[key];mean=averages[key];m=len(vals)
  assert m==dict(all20=20,dev2=2,held12=12,external6=6,fresh18=18)[g]
  n=sum(x for x,_,_ in vals)
  accepted=sum(a for _,a,_ in vals)
  exact=sum(x==384 for x,_,_ in vals)
  false=sum(x!=384 and a for x,a,_ in vals)
  true=accepted-false
  size=SIZE['f32' if method in CONTROLS else method]
  check(row,maps=m,hits=n,channels=384*m,rate=n/(384*m),exact=exact,accepted=accepted,bytes_per_matrix=size,bytes_for_pair=2*size,accepted_correct=true,accepted_wrong=false,rejected_correct=exact-true,rejected_wrong=m-exact-false,wrong_maps=m-exact)
  for tag,d in [('passed_among_wrong',m-exact),('wrong_among_accepted',accepted)]:
   if d:check(row,**{tag:false/d})
   else:assert row[tag]==''
  check(mean,maps=m,**{k:np.mean([float(r[k]) for _,_,r in vals]) for k in mean if k.startswith(('source_','target_'))})
 assert len(pool)==len(totals)
 print('Verified',len(rows),'orders and fixed acceptance decisions,',len(totals),'aggregate rows. Source payloads identical across tests.')
def replay():
 from channel_wire import encode,decode
 from repair_order import align
 exact=0
 for l in ('tha','ell','vie'):
  ref=data('channel_codec/'+l+'_0.npz')
  record=json.loads(str(ref['transport']));checks=json.loads(str(ref['metrics']))
  examples=data('../examples/'+l+'_tat.npz')
  for method,size in SIZE.items():
   pair=[]
   for side in ['source','target']:
    buf=encode(examples[side],method)
    assert len(buf)==size
    if sha256(buf).hexdigest()==record[method][side]['sha']:exact+=1
    K=decode(buf,method)
    assert np.isfinite(K).all() and np.allclose(K,K.T)
    pair.append(K)
    for wrong in (buf[:-1],buf+b'0'):
     try:decode(wrong,method)
     except ValueError:pass
     else:raise AssertionError('Malformed payload length accepted')
   if method not in ('raw8','mu8'):
    ans=align(*pair,mode='ratios')
    equal(ans['order'],ref['map_'+method])
    assert ans['passes_assignment']==checks[method][0]
  print(l,'passed all wire formats, with order replay for 12 correlation-compatible formats.')
 print('Byte-exact payloads for this platform',exact,'of',2*len(SIZE)*3)
 print('Eigenvector signs or numerical libraries can affect bytes. Agreement of orders is checked separately.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 recount()
 if '--examples' in sys.argv[1:]:replay()
