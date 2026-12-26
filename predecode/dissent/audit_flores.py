"""Re-read raw FLORES text, tokenize and audit the published channel packets.

No encoder inference. All inputs are read separately from the scoring routines.
"""
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
import csv,hashlib,tarfile,zipfile,json,os,unicodedata
CODES='afr_Latn amh_Ethi ben_Beng bul_Cyrl ces_Latn fin_Latn kat_Geor khm_Khmr mar_Deva swh_Latn urd_Arab yor_Latn'.split()
SPLITS=('dev','devtest')
PACKETS=Path('results/channel_flores_packets')
RAW=Path('data/flores200_dataset.tar.gz')
CACHE=Path('../cache/multilingual-e5-small')
SHA='b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6'
def digest(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def normalized(t):return ' '.join(unicodedata.normalize('NFKC',t).casefold().split())
def run():
 assert digest(RAW)==SHA
 weights={k:digest(CACHE/k) for k in ('tokenizer.json','config.json','model.safetensors')}
 tok=Tokenizer.from_file(str(CACHE/'tokenizer.json'));tok.no_padding();tok.no_truncation()
 stop=tok.token_to_id('</s>');unknown=tok.token_to_id('<unk>')
 rows={};report=[];matches={};perms=set();total=0
 with tarfile.open(RAW,'r|gz') as f:
  for info in f:
   path=Path(info.name)
   if path.stem not in CODES or path.suffix[1:] not in SPLITS:continue
   key=(path.stem,path.suffix[1:])
   assert key not in rows and info.isfile()
   assert path.as_posix()=='flores200_dataset/'+key[1]+'/'+key[0]+'.'+key[1]
   rows[key]=[s.strip() for s in f.extractfile(info).read().decode('utf-8').splitlines()]
 assert len(rows)==24
 assert {p.stem for p in PACKETS.glob('*.npz')}==set(CODES)
 for j,lang in enumerate(CODES):
  path=PACKETS/(lang+'.npz');total+=path.stat().st_size
  with zipfile.ZipFile(path) as a:
   assert not a.comment and len(a.namelist())==12
   assert all(z.file_size<200000 and not z.comment and not z.extra for z in a.infolist())
  with np.load(path,allow_pickle=False) as z:
   expected={'meta','rows_dev','rows_devtest'}|{name+'_'+part for name in ('f16','permutation','sha') for part in ('dev','devtest','both')}
   assert set(z.files)==expected
   m=json.loads(str(z['meta']))
   assert set(m)=={'archive','weights','language','torch','threads','dev','devtest','duplicates'}
   assert m['archive']==SHA and m['weights']==weights and m['language']==lang
   assert m['threads'] in (1,4) and m['torch'] in ('2.16.0+cpu','2.11.0+cpu')
   full=[];local=[]
   for h,split in enumerate((*SPLITS,'both')):
    p=z['permutation_'+split];buf=z['f16_'+split]
    assert p.dtype==np.dtype('int16') and np.array_equal(p,np.random.default_rng(722017+199*j+h).permutation(384))
    assert p.tobytes() not in perms;perms.add(p.tobytes())
    assert buf.dtype==np.dtype('uint8') and buf.shape==(147840,)
    assert hashlib.sha256(buf).hexdigest()==str(z['sha_'+split])
    x=buf.view('<f2')
    assert np.isfinite(x).all() and np.abs(x).max()==1 and np.all(x[np.cumsum(np.arange(1,385))-1]==1)
    if split=='both':continue
    data=rows[lang,split]
    order=np.random.default_rng(417591+113*j+1000000*h).permutation(len(data))[:512]
    assert np.array_equal(order,z['rows_'+split])
    selected=[data[i] for i in order]
    assert all(selected)
    ids=[tok.encode('query: '+s).ids for s in selected]
    assert all(v[-1]==stop for v in ids)
    truncated=sum(len(v)>512 for v in ids)
    ids=[v if len(v)<=512 else v[:511]+v[-1:] for v in ids]
    stats=dict(pool=len(data),truncated=truncated,tokens=sum(map(len,ids)),unknown=sum(v.count(unknown) for v in ids),max_length=max(map(len,ids)),duplicates=512-len(set(selected)))
    assert stats==m[split],(lang,split,stats,m[split])
    words=set(map(normalized,selected));local.append(words)
    matches[lang,split]=set(order.tolist())
    report.append(dict(language=lang,split=split,version=m['torch'],threads=m['threads'],**stats,normalized_duplicates=512-len(words),overlap_dev_devtest=0,sha256=digest(path)))
    full+=selected
   assert 1024-len(set(full))==m['duplicates']
   for r in report[-2:]:r['overlap_dev_devtest']=len(set.intersection(*local))
  print(lang,'checked',flush=True)
 with (PACKETS.parent/'channel_flores_source_check.csv').open('w') as stream:
  w=csv.DictWriter(stream,fieldnames=report[0]);w.writeheader();w.writerows(report)
 assert len(perms)==36
 print('Checked 36 packets,',total,'bytes,',sum(r['tokens'] for r in report),'tokens')
 for split in SPLITS:
  counts=[len(matches[l,split]&matches[k,split]) for i,l in enumerate(CODES) for k in CODES[:i]]
  print(split,'source ID overlap among language pairs',min(counts),np.mean(counts),max(counts))
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 os.environ['TOKENIZERS_PARALLELISM']='false'
 run()
