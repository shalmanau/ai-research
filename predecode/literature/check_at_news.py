"""Held-out AG News replication of a residual injection after block 0 FFN."""
from pathlib import Path
import numpy as np
import sys, hashlib, os, json, time
OUT=Path(__file__).resolve().parent
os.chdir(OUT.parent)
sys.path.insert(0,str(OUT.parent/'native'))
import torch as t
from llama import Llama
from rates import addend
from dose import apply as shifted,expand
from test_cache import tiny
LABEL=['raw','AT','post','only_ffn','direction','length']
AXES=['kl','nll','agree','accuracy']
def sha(x):
    return hashlib.sha256(x).hexdigest()
def pack(m):
    import pyarrow.parquet as pq
    source=Path('cache/w2-news.parquet')
    digest=sha(source.read_bytes())
    assert digest=='71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb'
    entries=pq.read_table(source,columns=['text'],use_threads=False)['text'].to_pylist()
    aa=json.loads(Path('data/hstart/manifest.json').read_text())['input']
    excluded=set(range(256))
    for k in ('news','news_extra'):
        excluded.update(np.asarray(aa[k]['rows']).reshape(-1).tolist())
    texts={entries[j].strip() for j in excluded}
    kept=set();rows=[];u=[]
    for j in np.random.default_rng(731927).permutation(len(entries)):
        s=entries[j].strip()
        if j in excluded or not s or s in texts:continue
        tok=m.tok.encode(s+'\n',add_special_tokens=False).ids
        if len(tok)<48 or tuple(tok[:48]) in kept:continue
        kept.add(tuple(tok[:48]));texts.add(s)
        rows.append(int(j));u.append(tok[:48])
        if len(u)==16:break
    ids=np.asarray(u,dtype='<i8')
    assert ids.shape==(16,48)
    record=dict(source=str(source),sha256=digest,seed=731927,excluded_rows=len(excluded),
        rows=rows,input_sha=sha(ids.tobytes()),shape=list(ids.shape))
    p=OUT/'at-news-input.json'
    if p.exists():assert json.loads(p.read_text())==record
    p.write_text(json.dumps(record,indent=2)+'\n')
    print('input',record,flush=True)
    return t.tensor(ids),record['input_sha']
def ratio(x,y):
    return float((x-y).norm()/y.norm())
def apply(m,h,D):
    # First dimension is the concatenation of five batches in LABEL[1:] order.
    x=h+addend(m,h,0)
    y=x.clone();y[:,1:]+=D
    u=x.unflatten(0,(5,-1));v=y.unflatten(0,(5,-1))
    r=u.norm(dim=-1,keepdim=True)/v.norm(dim=-1,keepdim=True)
    inputs=t.stack([v[0],u[1],v[2],v[3]*r[3],u[4]/r[4]])
    base=inputs.clone()
    base[1]=v[1]
    base[2]=u[2]
    a=base.flatten(0,1)+addend(m,inputs.flatten(0,1),1)
    a=a+addend(m,a,2)
    return a+addend(m,a,3)
@t.inference_mode()
def controls(m,x,D):
    normal=m.step(x,None,0)
    alt=shifted(m,x,D[None].expand(len(x),-1))
    mode=apply(m,x.repeat(5,1,1),D).unflatten(0,(5,-1))
    # Literal implementation after the FFN, independent of the two-stream formula.
    h=x+addend(m,x,0)
    h=h+addend(m,h,1)
    h[:,1:]+=D
    h=h+addend(m,h,2)
    h=h+addend(m,h,3)
    e=[ratio(mode[0],alt),ratio(mode[1],h),ratio(mode[:,:,:1],normal[:,:1].expand(5,-1,-1,-1))]
    print('one-step checks',m.D,e,flush=True)
    assert max(e)<.0002
@t.inference_mode()
def trial(m,ids,d,signature):
    t0=time.monotonic()
    z,_=m.trajectory(ids,12)
    controls(m,z[3][:2],3*d)
    f=[m.exit(z[10])]
    print('reference',round(time.monotonic()-t0,3),flush=True)
    for factor,k in ((3,8),(-3,12)):
        h=z[3].repeat(5,1,1)
        for i in range(3,k):
            h=apply(m,h,factor*d) if i<6 else m.step(h,None,i)
            print('sweep',k,i+1,round(time.monotonic()-t0,3),flush=True)
        e=ratio(m.exit(h[:,:1]),m.exit(z[k][:,:1]).repeat(5,1,1))
        assert e<.0003
        f.extend([m.exit(z[k])]+list(m.exit(h).chunk(5,dim=0)))
        print('first position error',e,flush=True)
    y=ids[:,5:].reshape(-1)
    features=t.stack(f)[:,:,4:-1].reshape(len(f),len(y),m.D)
    stats=np.full((len(f),len(y),4),np.nan,dtype='<f4')
    for start in range(0,len(y),96):
        part=slice(start,start+96)
        logt=m.unembed(features[0,part]).log_softmax(-1)
        prob=logt.exp();teacher=logt.argmax(-1)
        for i,zz in enumerate(features[:,part]):
            logp=m.unembed(zz).log_softmax(-1) if i else logt
            best=logp.argmax(-1)
            v=t.stack([(prob*(logt-logp)).sum(-1),-logp.gather(1,y[part,None])[:,0],
                        (best==teacher).float(),(best==y[part]).float()],-1)
            stats[i,part]=v.numpy()
        print('readout',start,round(time.monotonic()-t0,3),flush=True)
    assert np.isfinite(stats).all() and (stats[0,:,0]==0).all() and stats[:,:,0].min()>-.0001
    stats=stats.reshape(len(f),len(ids),-1,4)
    np.savez_compressed(OUT/'at-news.npz',stats=stats[1:].reshape(2,6,*stats.shape[1:]),teacher=stats[0],
            labels=np.array(LABEL),beta=[3,-3],k=[8,12],axes=np.array(AXES),input_sha=signature)
    for name,value in zip(['teacher']+LABEL*2,stats.mean((1,2),dtype='d')):
        print(name,*np.round(value,6),flush=True)
def main():
    t.manual_seed(4783);t.set_num_threads(1)
    m=tiny();x=m.E[t.randint(0,len(m.E),(3,12))]
    controls(m,x,.1*t.randn(64))
    if '--check' in sys.argv:return
    m=Llama('cpu')
    ids,signature=pack(m)
    raw=Path('reports/native/dose/dose.f32').read_bytes()
    assert sha(raw)=='a9e34368871879fee13f4e240c64449134d88bb8ace61fce5053329a6f1b9965'
    d=expand(m,t.tensor(np.frombuffer(raw,'<f4')))
    trial(m,ids,d,signature)
if __name__=='__main__':main()
