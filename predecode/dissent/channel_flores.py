"""One fixed E5 order-recovery study across 12 FLORES languages and two splits."""
from channel_synthetic_transfer import SOURCES,SEED,D,NAMES,PACKETS,LANGS,downstream,train_head,test_predictions,matrix,infer,get,save,digest,Solver,result,graph_accept
from pathlib import Path
import numpy as np
import sys,time,json
CODES='afr_Latn amh_Ethi ben_Beng bul_Cyrl ces_Latn fin_Latn kat_Geor khm_Khmr mar_Deva swh_Latn urd_Arab yor_Latn'.split()
SPLITS=('dev','devtest','both')
SOURCE=Path('results/channel_flores_packets')
OUT=Path('results/channel_flores');OUT.mkdir(exist_ok=True,parents=True)
def source_packets():
 streams={m:get(SOURCES,m+'.npz')['f16'].tobytes() for m in NAMES}
 streams['real']=get(PACKETS,'en_train.npz')['f16'].tobytes()
 return streams
def match(languages):
 buffers=source_packets()
 refs={m:matrix(b) for m,b in buffers.items()}
 for l in languages:
  if not (SOURCE/f'{l}.npz').exists():continue
  for s in SPLITS:
   path=OUT/f'{l}_{s}.npz'
   if path.exists():continue
   start=time.process_time()
   with np.load(SOURCE/f'{l}.npz') as raw:wire=raw['f16_'+s].tobytes()
   maps,diag=infer(refs,wire,True)
   with np.load(SOURCE/f'{l}.npz') as raw:p=raw['permutation_'+s]
   fields={'map_'+k:v.astype('int16') for k,v in maps.items()}
   save(path,permutation=p,right_sha=digest(wire),left_sha=json.dumps({k:digest(b) for k,b in buffers.items()}),diagnostics=json.dumps(diag),**fields)
   print(l,s,round(time.process_time()-start,1),{m:int(sum(p[v]==np.arange(D))) for m,v in maps.items()},flush=True)
def predict(languages):
 with np.load('../data/e5/massive_e5.npz') as e:
  train=e['en_dose_ids'];test=e['ru_test_ids']
  head=(e['en_dose'],train_head()[0])
  matrices={l:e[l+'_test'] for l in LANGS}
  data=list(downstream(e,test,matrices))
  assert [record[0] for record in data]==LANGS
  gold=np.stack([r[3] for r in data])
  save(OUT/'original.npz',test=test,training=train,languages=np.asarray(LANGS),gold=gold,answers=np.stack([r[2] for r in data]))
  for l in languages:
   for s in SPLITS:
    name=l+'_'+s
    path=OUT/(name+'_answers.npz')
    if path.exists() or not (OUT/(name+'.npz')).exists():continue
    start=time.process_time()
    pred=get(OUT,name+'.npz')
    p=pred['permutation']
    maps=dict(uniform12=pred['map_uniform12'],broken=np.arange(D),real=pred['map_real'])
    outputs=test_predictions(data,head,p,maps)
    fields={'pred_'+m:np.stack(yy) for m,yy in outputs.items()}
    save(path,permutation=p,training=train,test=test,**fields)
    print(l,s,round(time.process_time()-start,1),[int((p[v]==np.arange(D)).sum()) for v in maps.values()],flush=True)
if __name__=='__main__':
 flags=sys.argv[1:] or ['match','predict']
 names=[l for l in CODES if l in flags] or CODES
 if 'match' in flags:match(names)
 if 'predict' in flags:predict(names)
