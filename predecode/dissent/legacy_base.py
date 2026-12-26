"""Read only raw tensor records from a single SHA-256-pinned, pre-ZIP checkpoint.

There is deliberately no pickle.load, torch.load or execution of serialized
constructors. pickletools.genops disassembles the two short metadata records.
Raw contiguous CPU F32 buffers are copied into new arrays. For this one file
the metadata offsets and tensor counts are fixed by the public release.
"""
import hashlib,pickletools,json,math,io
import numpy as np
from pathlib import Path
EXPECTED='cce170910f4d4f3b45be025508f51ef1ad6a1de69f2d46dce7e4603ad31aaaeb'
LEDGER=Path('results/channel_lineage/base_tensors.json')
def parse(data):
 stream=io.BytesIO(data[:41320])
 stream.seek(137)
 ops=[(k.name,v) for k,v,_ in pickletools.genops(stream) if k.name not in ('BINPUT','LONG_BINPUT')]
 assert stream.tell()==38190
 words=[v for k,v in ops if k=='BINUNICODE' and v.endswith(('.weight','.bias'))]
 storages=[v for k,v,_ in pickletools.genops(stream) if k.name=='BINUNICODE']
 assert stream.tell()==41320
 points=[i for i,q in enumerate(ops) if q[0]=='BINPERSID']
 assert len(words)==len(set(words))==len(set(storages))==len(storages)==len(points)==199
 pairs={}
 for name,i in zip(words,points):
  assert ops[i-11]==('BINUNICODE',name)
  assert ops[i-5][0]=='BINUNICODE'
  tag=ops[i-5][1];size=ops[i-3][1]
  assert tag.isdigit() and tag not in pairs and ops[i+1]==('BININT1',0)
  if ops[i+3][0]=='TUPLE1':
   shape=(ops[i+2][1],)
   assert ops[i+4]==('BININT1',1) and ops[i+5][0]=='TUPLE1'
  else:
   assert ops[i+4][0]=='TUPLE2' and ops[i+7][0]=='TUPLE2'
   shape=(ops[i+2][1],ops[i+3][1])
   assert ops[i+5][1]==shape[1] and ops[i+6]==('BININT1',1)
  assert all(type(v) is int and v>0 for v in shape) and math.prod(shape)==size
  pairs[tag]=(name,shape,size)
 assert set(pairs)==set(storages)
 return [pairs[k] for k in storages]
def load_pinned(stream):
 import torch
 if not __debug__:raise RuntimeError('Assertions required')
 out={};records={}
 with stream.getbuffer() as data:
  if len(data)!=470657952 or hashlib.sha256(data).hexdigest()!=EXPECTED:raise ValueError('Pinned Microsoft checkpoint required')
  pos=41320
  for name,shape,size in parse(data):
   assert int.from_bytes(data[pos:pos+8],'little')==size
   pos+=8;end=pos+4*size
   records[name]=dict(shape=shape,sha256=hashlib.sha256(data[pos:end]).hexdigest())
   arr=np.frombuffer(data,dtype='<f4',count=size,offset=pos).reshape(shape).copy()
   out[name]=torch.from_numpy(arr)
   pos=end
  assert pos==len(data)
 LEDGER.write_text(json.dumps(records,indent=2,sort_keys=True))
 return out
