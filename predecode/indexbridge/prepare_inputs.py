"""One-time setup inside the isolated tree made by reproduce.py."""
from pathlib import Path
import sys,json,hashlib,subprocess
from download import fetch,get_corpus,DS
from embedding import WEIGHTS,models_or_fail,encode_suite
from speed import models
from reserve import split
EXTRA={
 'mini':('303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3','acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b'),
 'e5':('d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7','a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b')}

def prepare(limits):
 assert Path('../.isolated').is_file(), 'Use reproduce.py to create a fresh, isolated working tree.'
 weights=Path('../cache')
 hashes=json.loads(Path('corpus/hashes.json').read_text())
 for task in DS:
  get_corpus(Path('corpus'),task,hashes)
  split(task)
 for key in ('mini','e5'):
  models_or_fail(weights,key,True)
  repo,ref,_=WEIGHTS[key]
  for name,sha in zip(('special_tokens_map.json','tokenizer_config.json'),EXTRA[key]):
   fetch(f'https://huggingface.co/{repo}/resolve/{ref}/{name}',weights/models[key]/name,sha)
 for limit in limits:
  assert limit in (64,256)
  where=Path('local' if limit==64 else '../data/index256')
  encode_suite(Path('corpus'),weights,where,limit,hashes,False,None)
if __name__=='__main__':prepare([int(k) for k in sys.argv[1:]])
