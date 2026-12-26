import os,math,random,json,time,tempfile,hashlib,threading,concurrent.futures as cf,sys
from pathlib import Path
import numpy as np, requests,torch as t,torch.nn.functional as F,pyarrow.parquet as pq
from safetensors.torch import load_file
from tokenizers import Tokenizer
t.set_num_threads(2)
gpu=t.cuda.is_available()
dtype=t.float16 if gpu else t.float32
cache=Path('cache') if Path('cache').is_dir() else Path(tempfile.mkdtemp())
out=Path('data') if Path('data').is_dir() else Path('.')
smoke=bool(os.getenv('SMOKE'))
def fetch(url,local):
    p=cache/local
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():return p
    for attempt in range(5):
        try:
            with requests.get('https://huggingface.co/'+url,timeout=140,stream=True) as r:
                r.raise_for_status()
                tmp=p.with_suffix('.partial'+str(threading.get_ident()))
                with tmp.open('wb') as f:
                    for part in r.iter_content(2**20):f.write(part)
                tmp.replace(p)
            return p
        except Exception as e:
            print('fetch retry',local,type(e).__name__,flush=True)
            if attempt==4:raise
            time.sleep(2**attempt)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sync():
    if gpu:t.cuda.synchronize()
def run_on_devices(worker,jobs):
    count=max(1,t.cuda.device_count())
    def work(i):
        if gpu:t.cuda.set_device(i)
        for j in jobs[i::count]:
            worker(j,'cuda:'+str(i) if gpu else 'cpu')
            if gpu:t.cuda.empty_cache()
    print('devices',count, t.__version__,t.cuda.get_device_name() if gpu else 'cpu',flush=True)
    with cf.ThreadPoolExecutor(count) as pool:list(pool.map(work,range(count)))

def sq(split='train'):
    return pq.read_table(fetch('datasets/rajpurkar/squad/resolve/7b6d24c440a36b6815f21b70d25016731768db1f/plain_text/'+split+'-00000-of-00001.parquet',split+'.parquet')).to_pylist()
def sample(split,n):
    if split in ('learn','dev'):
        rows=sq()
        # Stable, article-disjoint development split within official training set.
        rows=[r for r in rows if (int(hashlib.sha256(r['title'].encode()).hexdigest(),16)%10==0)==(split=='dev')]
    elif split=='test':rows=sq('validation')
    elif split.startswith('x-'):
        lang=split[2:]
        rows=pq.read_table(fetch('datasets/google/xquad/resolve/51adfef1c1287aab1d2d91b5bead9bcfb9c68583/xquad.'+lang+'/validation-00000-of-00001.parquet',split+'.parquet')).to_pylist()
    else:return extra(split,n)
    rows=sorted(rows,key=lambda x:hashlib.sha256(('bridge041'+str(x['id'])).encode()).digest())
    return rows[:n]
def extra(split,n):
    if split.startswith('nq'):
        rows=pq.read_table(fetch('datasets/pminervini/NQ-Swap/resolve/3801dbf037c6f58b0e79246f2a8073ebe5656dad/data/dev-00000-of-00001.parquet','nq.parquet')).to_pylist()
        out=[]
        k={'nq':'org','nqs':'sub'}[split]
        for j,r in enumerate(rows):
            ctx=r[k+'_context'];aa=r[k+'_answer']
            out.append(dict(id='n'+str(j),context=ctx,question=r['question'],answers=dict(text=aa,answer_start=[ctx.find(a) for a in aa])))
    elif split=='sber':
        out=pq.read_table(fetch('datasets/kuznetsoffandrey/sberquad/resolve/deb870ee29b280657470f2c3851e9b23899fdbc3/sberquad/validation-00000-of-00001.parquet','sber.parquet')).to_pylist()
    else: raise KeyError(split)
    return sorted(out,key=lambda x:hashlib.sha256(('bridge041'+str(x['id'])).encode()).digest())[:n]
import gzip
@t.inference_mode()
def specialist():
    import os
    os.environ['USE_TF']='0';os.environ['USE_FLAX']='0'
    from transformers import AutoModelForQuestionAnswering
    dev='cuda' if gpu else 'cpu'
    t.set_num_threads(2 if gpu else min(4,os.cpu_count() or 2))
    loc='distilbert';rev='dfb8fa0e03905f0b6ea92133e56b6fef138015f2'
    def dl(file):
        return fetch('distilbert/distilbert-base-uncased-distilled-squad/resolve/'+rev+'/'+file,loc+'/'+file)
    dl('config.json');w=dl('model.safetensors')
    model=AutoModelForQuestionAnswering.from_pretrained(str(w.parent),local_files_only=True).to(dev).eval()
    tok=Tokenizer.from_file(str(dl('tokenizer.json')))
    tok.enable_truncation(max_length=512,stride=128,strategy='only_second')
    print('model',digest(w),flush=True)
    for split,n in [('test',2048),('nq',1024),('nqs',1024)]:
        rows=sample(split,n if not smoke else 5)
        window=[]
        for i,row in enumerate(rows):
            enc=tok.encode(row['question'],row['context'])
            window.extend((i,part) for part in [enc]+enc.overflowing)
        best=[(-math.inf,'')]*len(rows)
        window.sort(key=lambda z:len(z[1].ids))
        t0=time.monotonic()
        for j in range(0,len(window),12):
            sub=window[j:j+12];size=max(len(z.ids) for _,z in sub)
            ids=t.tensor([z.ids+[0]*(size-len(z.ids)) for _,z in sub],device=dev)
            o=model(input_ids=ids,attention_mask=ids.ne(0).long())
            start=o.start_logits.cpu().float().numpy();end=o.end_logits.cpu().float().numpy()
            for u,(i,z) in enumerate(sub):
                at=np.where(np.array([s==1 for s in z.sequence_ids]))[0]
                if not len(at):continue
                l=start[u,at];r=end[u,at]
                vals=np.lib.stride_tricks.sliding_window_view(np.pad(r,(0,47),constant_values=-1e4),48)+l[:,None]
                a,d=divmod(int(np.argmax(vals)),48)
                score=float(vals[a,d])
                if score>best[i][0]:best[i]=(score,rows[i]['context'][z.offsets[at[a]][0]:z.offsets[at[a+d]][1]].strip())
            if j%300==0:print(split,j,len(window),round(time.monotonic()-t0,1),flush=True)
        with gzip.open(out/('db-'+split+'-extract.json.gz'),'wt') as f:json.dump([[row['id'],best[i][1],best[i][0]] for i,row in enumerate(rows)],f)
        print(split,len(rows),'done',time.monotonic()-t0,flush=True)
if __name__=='__main__':specialist()
