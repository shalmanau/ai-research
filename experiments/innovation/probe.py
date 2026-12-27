"""I1: collect response forecasts on public archives. See protocol.md.
Run standalone in Kaggle or locally from the repository root.
"""
import os, sys, time, subprocess, hashlib, json
from pathlib import Path
ON_KAGGLE = Path('/kaggle/working').is_dir()
CACHE = Path('/kaggle/temp/i1') if ON_KAGGLE else Path('local/cache')
OUT = Path('/kaggle/working') if ON_KAGGLE else Path('local/i1')
MODEL = 'amazon/chronos-2'
MREV = '915ec4364a8c2ad819c5cbfaf17fb092943969b0'
DREV = 'eeecad0b82a8c237e212ce6f8d1abecb513e2cec'
SOURCES = ('exchange_rate m4_hourly m4_weekly monash_fred_md monash_pedestrian_counts '
           'monash_electricity_hourly nn5 solar_1h taxi_1h monash_traffic').split()
if ON_KAGGLE and __name__ == '__main__':
    subprocess.check_call([sys.executable,'-m','pip','install','-q','--disable-pip-version-check',
                           'chronos-forecasting==3.0.0','transformers==5.27.1'])
import numpy as np
import pyarrow.parquet as pq
import requests

def download(url,dst):
    if not dst.exists():
        dst.parent.mkdir(parents=True,exist_ok=True)
        for k in range(4):
            try:
                with requests.get(url,timeout=(25,120),stream=True) as resp:
                    if not resp.ok:
                        raise ValueError(f'HTTP {resp.status_code}')
                    tmp = dst.with_suffix('.partial')
                    with tmp.open('wb') as f:
                        for b in resp.iter_content(2**20):f.write(b)
                    tmp.rename(dst)
                break
            except Exception as e:
                print('fetch',dst.name,type(e).__name__,k,flush=True)
                if k==3: raise RuntimeError('download failed: '+dst.name) from None
                time.sleep(2**k)
    with dst.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def select(source, length=96,horizon=24, cap=320):
    filename = CACHE/(source+'.parquet')
    digest = download(f'https://huggingface.co/datasets/autogluon/chronos_datasets/resolve/{DREV}/{source}/train-00000-of-00001.parquet', filename)
    field = 'power_mw' if source == 'solar_1h' else 'target'
    t = pq.read_table(filename,columns=[field])[field]
    obs = []; ids = []
    stats = dict(source=source,sha256=digest,series=len(t),short=0,constant=0,nonfinite=0)
    for i,arr in enumerate(t):
        values = arr.values.to_numpy(zero_copy_only=False).astype('float64')
        n = min(40,(len(values)-length)//horizon)
        if n<1:
            stats['short']+=1
        for offset in range(n):
            start=len(values)-(1+offset)*horizon
            w=values[start-length:start+horizon]
            if not np.isfinite(w).all():stats['nonfinite']+=1; continue
            if np.ptp(w[:length])<=0:stats['constant']+=1; continue
            obs.append(w)
            ids.append([i,start])
    stats['available']=len(obs)
    if not obs: raise ValueError(source+' has no eligible windows')
    rng=np.random.default_rng(411)
    take=np.sort(rng.choice(len(obs),min(cap,len(obs)),replace=False))
    stats['selected']=len(take)
    v=np.stack([obs[i] for i in take])
    idx=np.array(ids)[take]
    x,y=v[:,:length],v[:,length:]
    center=x.mean(1,keepdims=True)
    scale=x.std(1,keepdims=True)
    return dict(x=((x-center)/scale).astype('float32'), x_eval=(x-center)/scale, y=(y-center)/scale,
                center=center, scale=scale, idx=idx),stats

def getmodel(device):
    import torch,chronos,transformers
    from chronos import Chronos2Pipeline
    md=CACHE/MODEL.split('/')[-1]
    meta={'model':MODEL,'revision':MREV,'torch':torch.__version__,'chronos':chronos.__version__,
          'transformers':transformers.__version__,'device':device,'numpy':np.__version__}
    if device=='cuda':meta['gpu']=torch.cuda.get_device_name()
    for f in ('config.json','model.safetensors'):
        meta[f]=download(f'https://huggingface.co/{MODEL}/resolve/{MREV}/{f}',md/f)
    m=Chronos2Pipeline.from_pretrained(str(md),device_map=device,dtype=torch.float32,local_files_only=True)
    m.model.eval()
    print('model',meta,flush=True)
    return m,meta

def query(m,x,h):
    import torch
    start=time.perf_counter()
    with torch.inference_mode():
        pred=m.predict(torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))[:,None,:],
                       prediction_length=h, batch_size=128,cross_learning=False)
    q=torch.cat(pred,0).float().cpu().numpy().transpose(0,2,1)
    assert q.shape==(len(x),h,21) and np.isfinite(q).all(),q.shape
    return q,time.perf_counter()-start

def collect(panel,m,query_fn=query):
    x=panel['x']; h=panel['y'].shape[1]
    q,tq=query_fn(m,x,h)
    d,td=query_fn(m,np.diff(x,axis=1),h)
    # Subsequent medians condition on a fresh hypothetical value, never y.
    low,high=np.sort(q[:,0],axis=1)[:,[2,18]].T
    a=np.concatenate([np.c_[x,y0] for y0 in (low,high)])
    qa,ta=query_fn(m,a,h)
    plus,minus=x.copy(),x.copy()
    delta=np.maximum(1e-6,(high-low)/2)
    plus[:,-1]+=delta; minus[:,-1]-=delta
    qr,tr=query_fn(m,np.concatenate([minus,plus]),h)
    panel.update(q=q,d=d,lo=qa[:len(x)],hi=qa[len(x):],lower=low,upper=high,
                 minus=qr[:len(x)],plus=qr[len(x):],delta=delta)
    return dict(level=tq,diff=td,append2=ta,observed2=tr)

def run():
    OUT.mkdir(exist_ok=True,parents=True)
    only_data='--data-only' in sys.argv
    if not only_data:
        import torch
        device='cuda' if torch.cuda.is_available() else 'cpu'
        torch.manual_seed(411)
        if ON_KAGGLE: assert device=='cuda'
        else:torch.set_num_threads(1)
        m,meta=getmodel(device)
        (OUT/'model.json').write_text(json.dumps(meta,indent=2))
    stats=[]
    for src in SOURCES:
        try:
            panel,s=select(src)
            if not only_data:
                s.update(seconds=collect(panel,m))
                np.savez_compressed(OUT/(src+'.npz'),**panel)
        except Exception as e:
            s={'source':src,'failed':type(e).__name__,'why':str(e).split('?')[0][:130]}
        stats.append(s)
        print(s,flush=True)
        (OUT/('data.json' if only_data else 'inference.json')).write_text(json.dumps(stats,indent=2))
    if any('failed' in s for s in stats):print('incomplete panel, see logs',flush=True)

if __name__=='__main__': run()
