"""Public checkpoints only. No custom HF code is run when loading the tensors."""
from pathlib import Path
import requests,sys,hashlib,time,os,json
BASE=Path('cache/native')
SOURCES={
 'stories':('KrzysztofZawisla/looped-lm-tinystories-55M','b6f979b438e1b0a33160fb900078f9153e1eb71e'),
 'llama':('Mihara-bot/LoopLM-Llama3Arch-2x10-Muon','a61a18bab07d1f2fd09aa59fa76a47a17185aeb8'),
 'ifm':('IFM/LoopedLM-P2-huginn-s-fixed-r5','17cdf78e0d9fd8d19bba07ed800875e1de5675fd'),
}
def download(url,p):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():return p
    for attempt in range(5):
        try:
            q=p.with_suffix(p.suffix+'.'+str(os.getpid())+'.tmp')
            with requests.get(url,timeout=(15,120),stream=True) as resp:
                resp.raise_for_status()
                with q.open('wb') as f:
                    for part in resp.iter_content(2**20):f.write(part)
            q.replace(p)
            return p
        except Exception as e:
            print('fetch retry',p,type(e).__name__,flush=True)
            if attempt==4:raise
            time.sleep(2**attempt)
def get(tag,f):
    repo,rev=SOURCES[tag]
    return download('https://huggingface.co/'+repo+'/resolve/'+rev+'/'+f,BASE/repo.split('/')[1]/f)
def manifest(tag):
    repo,rev=SOURCES[tag]
    p=download('https://huggingface.co/api/models/'+repo+'/revision/'+rev,BASE/repo.split('/')[1]/'manifest.json')
    data=json.loads(p.read_bytes());assert data['sha']==rev
    return [r['rfilename'] for r in data['siblings']]
def sha(f):
    with open(f,'rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()
if __name__=='__main__':
    tag=sys.argv[1]
    names=manifest(tag)
    print(tag,names,flush=True)
    for f in names:
        if f in ('README.md','config.json','tokenizer.json','tokenizer/tokenizer.json') or f.endswith('.py'):
            p=get(tag,f)
            print(p,sha(p),flush=True)
    if 'weight' in sys.argv:
        for f in names:
            if f.endswith('.safetensors'):
                p=get(tag,f)
                print(p,sha(p),flush=True)
