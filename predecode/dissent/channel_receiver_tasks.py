"""Apply a fixed English MASSIVE classifier to old and revised interpretations of existing F16 packets."""
from channel_external import downstream,test_predictions,train_head,LANGS,D,TAT,LANGMAP,NEW
from channel_boundary import LANGUAGES,PACKETS,OUT,save
from channel_pooled import text_sets,sentences
from pathlib import Path
import numpy as np
import json,time,hashlib
TARGET=Path('results/channel_receiver_tasks')
TARGET.mkdir(parents=True,exist_ok=True)
def digest(array):return hashlib.sha256(array.tobytes()).hexdigest()
def get(folder,name):
 with np.load(folder/name) as f:return dict(f)
def read(l):
 b=get(PACKETS,l+'_main.npz')
 f16=get(OUT,l+'_main.npz')
 f32=get(OUT,l+'_float.npz')
 mapctl=get(Path('results/channel_mapbasis'),l+'.npz')
 p=b['permutation']
 for entry,codec in ((f16,'f16'),(f32,'f32'),(mapctl,'f16')):
  assert np.array_equal(p,entry['permutation']) and str(entry['right_sha'])==digest(b[codec])
 choices=dict(original=np.argsort(p),broken=np.arange(D),old_ratios=f16['map_old_ratios'],
              old_pair=f16['map_old_pair'],moment3=f16['map_moment3'],map_plane=mapctl['map_map_plane'],
              full_ratios=f32['map_old_ratios'])
 return p,b['rows'],choices
def run():
 meta=json.loads((TAT/'tatoeba_e5.json').read_text())
 assert meta['weights']==json.loads(Path('../data/e5/massive_e5.json').read_text())['weights']
 with np.load(TAT/'tatoeba_e5.npz') as tat:text,lang,rows,Z=sentences(meta,tat)
 source=get(PACKETS,'en_train.npz')['rows']
 with np.load('../data/e5/massive_e5.npz') as e:
  train=e['en_dose_ids'];test=e['ru_test_ids']
  both=np.r_[source,train]
  assert len(set(both)|set(test))==2*1536+2974
  spellings,queries=text_sets(both,test)
  head=(e['en_dose'],train_head()[0])
  matrices={l:e[l+'_test'] for l in LANGS}
  data=list(downstream(e,test,matrices))
  assert [record[0] for record in data]==LANGS
  gold=np.stack([r[3] for r in data])
  for l in LANGUAGES:
   path=TARGET/(l+'.npz')
   if path.exists():continue
   start=time.process_time()
   p,ids,choices=read(l)
   outputs=test_predictions(data,head,p,choices)
   code=LANGMAP.get(l,l)
   index=np.flatnonzero(lang==code)[ids]
   assert np.array_equal(rows[index],ids)
   words=set(x for j in index for x in text[j])
   assert len(words)==len(ids)*2 and not words&spellings
   seen=words|spellings
   fresh=np.asarray([[a not in seen and b not in seen for a,b in zip(queries[t],queries['en'])] for t in LANGS])
   record=dict(permutation=p,training=train,source=source,test=test,target_rows=ids,languages=np.asarray(LANGS),
               fresh=fresh,gold=gold,raw_sha=np.asarray([digest(matrices[t]) for t in LANGS]),
               obs_sha=np.asarray([digest(matrices[t][:,p].copy()) for t in LANGS]))
   for m,pi in choices.items():
    record['map_'+m]=pi.astype('int16');record['pred_'+m]=np.stack(outputs[m])
   save(path,**record)
   print(l,len(ids),round(time.process_time()-start,1),{m:int(sum(p[v]==np.arange(D))) for m,v in choices.items()},flush=True)
if __name__=='__main__':run()
