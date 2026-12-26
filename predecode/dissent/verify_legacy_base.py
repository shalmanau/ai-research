"""Stream the independent public safetensors conversion to verify tensor hashes."""
from legacy_base import LEDGER
import requests,json,hashlib
URL='https://huggingface.co/microsoft/Multilingual-MiniLM-L12-H384/resolve/d71b3dab802f265324697876f4be37dd61ec3160/model.safetensors'
DIGEST='f34b11cffb1b753fedbe48737a4957e023f410c23a5898ba60e6f60dd9fa61bc'
def verify():
 src=json.loads(LEDGER.read_text())
 h=hashlib.sha256()
 with requests.get(URL,stream=True,timeout=140) as r:
  if r.status_code!=200:raise RuntimeError(r.status_code)
  def take(n):
   z=r.raw.read(n)
   assert len(z)==n
   h.update(z)
   return z
  length=int.from_bytes(take(8),'little')
  assert 0<length<1_000_000
  metadata=json.loads(take(length))
  metadata.pop('__metadata__',None)
  assert set(metadata)==set(src)
  pos=0
  for name,v in sorted(metadata.items(),key=lambda z:z[1]['data_offsets'][0]):
   lo,hi=v['data_offsets'];assert lo==pos and v['dtype']=='F32' and v['shape']==src[name]['shape']
   th=hashlib.sha256()
   while pos<hi:
    raw=take(min(hi-pos,1<<20));th.update(raw);pos+=len(raw)
   assert th.hexdigest()==src[name]['sha256'],name
  assert not r.raw.read(1) and h.hexdigest()==DIGEST
 record=dict(checkpoint=URL,sha256=DIGEST,verified=len(src),ledger=hashlib.sha256(LEDGER.read_bytes()).hexdigest())
 LEDGER.with_name('base_conversion_check.json').write_text(json.dumps(record,indent=2))
 print('Verified',len(src),'identical tensors with independent conversion.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 verify()
