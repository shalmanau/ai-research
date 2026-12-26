import os,requests, pathlib,gzip,json,collections
P=pathlib.Path('data');P.mkdir(exist_ok=True)
tasks={'massive':('mteb/amazon_massive_scenario/resolve/58871793b91addb7c5f7afff26ccf08737fb6697/{s}/{l}.json.gz',['zh-CN','en','ja','zh-TW','ru','es','fr','de','ko','ar']),'review':('mteb/amazon_reviews_multi/resolve/c379a6705fec24a2493fa68e011692605f44e119/{l}/{s}.jsonl',['zh','en','ja','de','fr','es'])}
def read(task,lang,split):
 path=P/f'{task}-{lang}-{split}.json.gz'
 if not path.exists():
  r=requests.get('https://huggingface.co/datasets/'+tasks[task][0].format(l=lang,s=split),timeout=45);r.raise_for_status()
  buf=r.content
  if buf[:2]!=b'\x1f\x8b':buf=gzip.compress(buf)
  path.write_bytes(buf)
 return [json.loads(x) for x in gzip.decompress(path.read_bytes()).splitlines()]
if __name__=='__main__':
 import time
 for s in ['validation','test']:
  for task,(_,langs) in tasks.items():
   for l in langs:
    try:
     rows=read(task,l,s); print(task,l,s,len(rows),rows[0],collections.Counter(a.get('label') for a in rows),flush=True)
    except Exception as e: print(e)
    time.sleep(.25)
