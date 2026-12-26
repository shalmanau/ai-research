"""Causal teacher-forced ranks of the observed token. No target text enters published logs."""
import os,sys,time,json,csv,hashlib
from pathlib import Path
from guard.rank_assets import fetch,REV,TOK,WEIGHTS
from guard.crosscheck import records
import numpy as np
def examples(part,n):
    tasks=[[] for i in range(4)]
    for t,i,p,y in records(part):
        if 1<=len(p)<=512:
            key=hashlib.sha256(('CA-rank-1/'+i).encode()).hexdigest()
            tasks[t].append((key,i,t,p,y[:256]))
    for a in tasks:a.sort()
    assert min(map(len,tasks))>=n
    for j in range(n):
        for a in tasks:yield j,a[j]
def load(root,dtype,device,nt):
    import torch as t
    t.set_num_threads(nt)
    from transformers import AutoModelForCausalLM
    m=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,use_safetensors=True,
                dtype=getattr(t,dtype),attn_implementation='sdpa',trust_remote_code=False).eval().to(device)
    assert m.config.model_type=='qwen3'
    return m
def hidden(m,p,y):
    import torch as t
    a=t.tensor([p+y[:-1]],dtype=t.long,device=m.device)
    return m.model(input_ids=a,use_cache=False).last_hidden_state[0,-len(y):]
def ranks(m,h,y):
    import torch as t
    out=[]
    for j in range(0,len(y),32):
        logits=m.lm_head(h[j:j+32]).float()
        ids=t.tensor(y[j:j+32],dtype=t.long,device=logits.device).view(-1,1)
        vals=logits.gather(1,ids)
        if not t.isfinite(logits).all():raise ValueError('bad logits')
        tied=(logits==vals)&(t.arange(logits.size(1),device=logits.device)[None,:]<ids)
        a=((logits>vals)|tied).sum(-1).clamp_max(64)+1
        out.extend(a.cpu().tolist())
    assert len(out)==len(y) and min(out)>=1
    return bytes(out)
def metadata(dtype,device,nt):
    import torch as t,transformers
    return dict(model_rev=REV,weights=WEIGHTS,tokenizer=TOK,torch=t.__version__,transformers=transformers.__version__,
                precision=dtype,device=device,threads=nt,limit=256,prompt_cap=512,larger_than_64=65)
def compute(part,n,dtype='float32',device='cpu',nt=1,start=0,prefix='results',max_seconds=100000):
    begin=time.monotonic()
    import torch as t
    root=fetch();m=load(root,dtype,device,nt)
    name=Path(prefix)/f'ca-{part}-{dtype}-{start}';name.parent.mkdir(exist_ok=True,parents=True)
    opt=metadata(dtype,device,nt)
    print('loaded',sum(x.numel() for x in m.parameters()),round(time.monotonic()-begin,3),opt,flush=True)
    prior=[]
    if name.with_suffix('.csv').is_file():
        with name.with_suffix('.csv').open() as f:prior=list(csv.DictReader(f))
        assert opt==json.loads(name.with_suffix('.json').read_text())
    name.with_suffix('.json').write_text(json.dumps(opt,sort_keys=True,indent=2)+'\n')
    t0=time.monotonic();ts=0;ys=0;idx=0;total=0
    with t.inference_mode(),name.with_suffix('.csv').open('a') as f:
        writer=None
        for j,(k,i,g,p,y) in examples(part,n):
            if j<start:continue
            if idx<len(prior):
                old=prior[idx]
                assert old['id']==i and int(old['tokens'])==len(y) and len(old['ranks'])==2*len(y)
                idx+=1
                continue
            tick=time.monotonic();h=hidden(m,p,y)
            raw=ranks(m,h,y)
            duration=time.monotonic()-tick
            if total==0 or (total<4 and part=='dev'):
                y2=y[:min(11,len(y))]
                line=hidden(m,p,y2);r2=ranks(m,line,y2)
                new=y2+([256]*max(0,len(y)-len(y2)))
                other=hidden(m,p,new)[:len(y2)]
                gap=float((h[:len(y2)]-other).abs().max())
                assert gap<1e-4 and ranks(m,other,y2)==raw[:len(y2)]
                print('causal',j,g,len(y2),sum(x!=q for x,q in zip(raw,r2)),gap,'shape_gap',
                      round(float((h[:len(y2)]-line).abs().max()),5),flush=True)
            row=dict(order=j,task=g,id=i,prompt=len(p),tokens=len(y),ranks=raw.hex(),seconds=round(duration,5))
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=row)
                if not prior:writer.writeheader()
            writer.writerow(row);f.flush()
            total+=1;ts+=len(p)+len(y)-1;ys+=len(y)
            wall=time.monotonic()-t0
            if total<=5 or total%8==0:
                print('ranked',j,g,len(p),len(y),round(duration,3),'n',total,'tokens',ts,ys,
                      'wall',round(wall,2),'tps',round(ts/wall,2),flush=True)
            if g==3 and time.monotonic()-begin+1.25*4*wall/total>max_seconds:break
    print('done',idx,total,ts,ys,'seconds',round(time.monotonic()-begin,2))
if __name__=='__main__':compute(sys.argv[1],int(sys.argv[2]),*sys.argv[3:5],**dict(zip(
         ('nt','start','max_seconds'),map(int,sys.argv[5:8]))))
