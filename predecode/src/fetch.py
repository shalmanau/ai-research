from pathlib import Path
import requests,sys,time,json,hashlib,concurrent.futures as cf
base='https://huggingface.co/'
def fetch(t):
 url,p,sha=t
 for k in range(6):
  try:
   if p.is_file():return
   if k>0:url=url.split('?')[0]+'?download=true&x='+str(time.time_ns())
   print('start',p,flush=True)
   with requests.get(url,stream=True,timeout=80) as r:
    if r.status_code!=200:raise ValueError((r.status_code,r.text[:160]))
    h=hashlib.sha256()
    with open(str(p)+'.part','wb') as f:
     for block in r.iter_content(2**20):f.write(block);h.update(block)
    if sha:assert h.hexdigest()==sha,(h.hexdigest(),sha)
   Path(str(p)+'.part').rename(p);print('done',p,p.stat().st_size,flush=True)
   return
  except Exception as e: print('error',p,str(e)[:230],flush=True);time.sleep(k+1)
 raise RuntimeError(p)
def files(m):
 d=Path('cache')/m.split('/')[-1];d.mkdir(exist_ok=True,parents=True)
 r=requests.get(base+'api/models/'+m+'?blobs=true').json()
 Path('data',d.name+'.json').write_text(json.dumps(r,indent=2))
 for item in r['siblings']:
  f=item['rfilename']
  if '/' not in f and (f in ['config.json','generation_config.json','tokenizer_config.json','tokenizer.json','special_tokens_map.json','tokenizer.model','chat_template.jinja','model.safetensors.index.json','vocab.json','merges.txt'] or (f.startswith('model') and f.endswith('.safetensors'))):
   yield (base+m+'/resolve/'+r['sha']+'/'+f,d/f,item.get('lfs',{}).get('sha256'))
if __name__=='__main__':
 with cf.ThreadPoolExecutor(8) as ex: list(ex.map(fetch,[t for m in sys.argv[1:] for t in files(m)]))
