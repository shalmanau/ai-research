"""Causal branches on a single trajectory. Baseline answers always read native caches."""
import os,time,sys,json,math,hashlib
import numpy as np
from pathlib import Path
import torch as t
from thought.ouro import Weights,Store,Decode
from thought.assets import MODELS,DS,getmodel,dataset_file,file_sha
from thought.questions import sign,select,QCodec,Tokenizer
from decimal import Decimal
ARMS=['shift','mirror','other','key','value','neutral','challenge']
SLOTS={'shift':('shift',0),'mirror':('mirror',0),'other':('shift',1),'key':('k',0),'value':('v',0),'identity':('same',0)}

def tic(m):
    if m.dev.type=='cuda':t.cuda.synchronize(m.dev)
    return time.perf_counter()
def matched(a,b,task):
    if task=='arc':return int(a==b)
    if not a:return 0
    return int(Decimal(a)==Decimal(b))
def readout(s,z,position,arm,*,record=False):
    mode=SLOTS.get(arm)
    if mode is not None:slot,old=s.probe_slot(*mode)
    try:
        h,mass=s.read(z,position,detail=True,record=record)
        return s.m.logits(h),h,mass
    finally:
        if mode is not None:slot.copy_(old)
def diagnosis(s,tk,pos,arms,verify,record):
    m=s.m
    logged={};meters={};gates=None;exits=None
    # The last read also supplies the KV of the short suffix for every
    # subsequent digit in observe(). Always materialise the native suffix last.
    ident=None
    for name in list(arms)+(['identity'] if verify else [])+['plain']:
        tokens=getattr(tk,name) if name in ('neutral','challenge') else tk.suffix
        z=t.tensor([tokens]*s.B,device=m.dev)
        t0=tic(m)
        out,h,mass=readout(s,z,pos,name,record=record)
        if name=='plain':
            first=out[-1].argmax(-1)
            gates=t.sigmoid(h.float()@m.gw.T+m.gb).squeeze(-1).T
            exits=out
        meters[name]=tic(m)-t0
        if name=='identity':ident=out
        logged[name]=(out[-1],mass)
    if verify:assert t.equal(ident,exits),'identity probe discrepancy'
    assert all(t.isfinite(a).all() for a,_ in logged.values()) and t.isfinite(exits).all()
    return first,gates,exits,logged,meters

def observe(dec,tk,first,pos,task):
    if task=='arc':return first[:,None]
    vals=[first]
    for j in range(11):vals.append(dec(vals[-1],pos+len(tk.suffix)+j))
    return t.stack(vals,dim=1)

def summarize(tk,task,choices,gate,exits,logged,ids,index):
    # All features depend only on the current causal prefix. The label is not an input.
    abc=tk.abc[:len(choices)] if task=='arc' else tk.digits
    alph='ABCDE' if task=='arc' else '0123456789-'
    ids=ids.tolist()
    if task=='arc':
        a=alph[int(exits[-1,index,abc].argmax())]
        n=1;valid=int(ids[0] in abc)
    else:a,n,valid=tk.number(ids)
    label0=alph[abc.index(ids[0])] if ids[0] in abc else '?'
    out=dict(answer=a,rawfirst=label0,format=valid,cost=n,gate=gate[index].tolist(),branches={})
    # all first-answer candidates and out-of-set mass. Store log probabilities, not text.
    for j in range(4):logged['r'+str(j+1)]=(exits[j],None)
    p=exits[-1,index].double().log_softmax(-1)
    for name,(logits,mass) in logged.items():
        z=logits[index].double().log_softmax(-1)
        u=z.exp();v=p.exp()
        ok=z[abc]
        other=[float(-(z*u).sum()),float((v*(p-z)).sum()),float((u*(z-p)).sum()),
               float((u-v).abs().sum()*.5),float(u.max()),int(z.argmax()),float(u[abc].sum())]
        out['branches'][name]=dict(log=ok.tolist(),summary=other)
        if mass is not None:out['branches'][name]['mass']=mass[index].tolist()
    return out

@t.inference_mode()
def runpack(s,dec,tk,prompts,choices,task,caps=(48,120,192),arms=ARMS,verify=False,record=False):
    """No label arguments. Capped continuation never sees another branch.
    Cache positions at and past the cursor are scratch, masked on all causal reads.
    """
    assert len(prompts)==s.B and max(map(len,prompts))+max(caps)+max(len(tk.challenge),len(tk.suffix)+12)<=s.C
    m=s.m
    t0=tic(m)
    prefix,nxt=s.process(prompts)
    timings={'prefill':tic(m)-t0}
    out=[{} for _ in prompts]
    stopped=t.full_like(nxt,99999)
    active=0;tokens=[]
    for cap in caps:
        t0=tic(m)
        for k in range(active,cap):
            done=(nxt<=2)|(nxt==4)
            stopped=t.where(done & (stopped>k),k,stopped)
            tokens.append(nxt)
            nxt=dec(nxt,prefix+k)
        active=cap
        stopped=t.where(((nxt<=2)|(nxt==4)) & (stopped>cap),cap,stopped)
        elapsed=tic(m)-t0
        used=stopped.clamp_max(cap)
        pos=prefix+used
        do_check=verify and cap==caps[0]
        if do_check:
            # check native next-token output after a real causal fork
            saved=dec(nxt,prefix+cap)
        first,gates,exits,logged,meters=diagnosis(s,tk,pos,arms if cap==caps[0] else [],do_check,record and cap==caps[0])
        t0=tic(m)
        ids=observe(dec,tk,first,pos,task)
        meters['answer']=tic(m)-t0
        if do_check:
            redone=dec(nxt,prefix+cap)
            assert t.all((stopped<=cap)|(redone==saved)),'contaminated history'
        codes=t.stack(tokens,dim=1).cpu().numpy()
        used0=used.tolist();end=stopped.tolist()
        gates=gates.cpu();exits=exits.cpu()
        logged={k:(v.cpu(),a.cpu() if a is not None else None) for k,(v,a) in logged.items()}
        for i in range(len(prompts)):
            row=summarize(tk,task,choices[i],gates,exits,logged,ids[i].cpu(),i)
            row.update(used=used0[i],ended=int(end[i]<=cap),
                       path=hashlib.sha256(codes[i,:used0[i]].astype('<i4').tobytes()).hexdigest())
            out[i][str(cap)]=row
        timings[str(cap)]={'decode':elapsed,**meters}
    return out,timings
