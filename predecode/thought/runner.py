"""Driver for preregistered read-only and counterfactual prompts. No runtime network beyond pinned artifacts."""
import os,sys,time,json,gzip,math,shutil,tempfile,traceback
from pathlib import Path
import numpy as np
import torch as t
from thought.ouro import Weights,Store,Decode
from thought.assets import MODELS,DS,getmodel,dataset_file,file_sha
from thought.questions import sign,select,QCodec,Tokenizer
from thought.trial import tic,runpack,matched,ARMS

def prepare(root,sets,tag):
    folder=getmodel(root,tag)
    info={'suffix_cache_version':3,'model':MODELS[tag],'torch':str(t.__version__),'cuda':str(t.version.cuda),'data':{}}
    for task,split,start,n in sets:
        info['data'][task+'-'+split]={'revision':DS[task][1],'sha256':file_sha(dataset_file(root,task,split))}
    return folder,info

def encode_rows(root,tk,task,split,start,n):
    rows=select(root,task,split,start,n)
    for i,r in enumerate(rows):
        r['tokens']=tk.encode(r.pop('prompt'))
        r['rank']=i+start
        assert r['tokens'][0]==1 and r['tokens'][-2:]==[3,198]
    assert len({r['id'] for r in rows})==len(rows)>0
    return rows

def save_batch(path,entries,out,task,timings,notes):
    records=[]
    for e,a in zip(entries,out):
        r={k:v for k,v in e.items() if k not in ('tokens','prompt','label')}
        r.update(length=len(e['tokens']),trace=a)
        for key,row in a.items():
            row['hit']=matched(row['answer'],e['label'],task)
            row['tokenhit']=int(row['rawfirst']==e['label'][0])
        records.append(r)
    payload=dict(records=records,timing_s=timings,metadata=notes)
    body=json.dumps(payload,allow_nan=False,separators=(',',':'),sort_keys=True).encode()
    with gzip.GzipFile(str(path)+'.part','wb',mtime=0) as f:f.write(body)
    Path(str(path)+'.part').replace(path)
    return len(records)

def job(root,dest,tag,groups,index=0,N=1,device='cpu',dt='bf16',max_batch=16,
        graphs=True,caps=(48,120,192),arms=ARMS,quick=False):
    base=time.monotonic();folder,info=prepare(root,groups,tag)
    tk=QCodec(Tokenizer.from_file(str(folder/'tokenizer.json')))
    gd=device!='cpu'
    if gd:
        t.cuda.set_device(device)
        t.cuda.set_stream(t.cuda.Stream(device=device))
        t.backends.cuda.matmul.allow_tf32=False
        info['gpu']=t.cuda.get_device_name(device)
    dtype={'fp16':t.float16,'bf16':t.bfloat16,'fp32':t.float32}[dt]
    with t.inference_mode():
        m=Weights(folder,device,dtype,fuse=gd)
        params=m.L*m.R*2*m.W*m.E.element_size()
        jobs=[]
        for task,split,start,n in groups:
            allrows=encode_rows(root,tk,task,split,start,n)
            active=sorted(allrows,key=lambda e:(len(e['tokens']),e['rank']))[index::N]
            for z in active:
                need=len(z['tokens'])+max(caps)+max(len(tk.challenge),len(tk.suffix)+12)+2
                cap=max(384,math.ceil(need/128)*128)
                if gd:
                    room=(6.0 if tag=='14' else 4.7)*(1024**3)
                    B=max(1,min(max_batch,int(room/(params*cap))))
                else:B=max_batch
                jobs.append((cap,B,task,split,z))
        shapes=sorted(set((a,b) for a,b,*_ in jobs))
        verified=False
        for cap,B in shapes:
            sets={}
            for c,b,task,split,z in jobs:
                if c==cap and b==B:sets.setdefault((task,split),[]).append(z)
            ident='bt-'+tag+'-'+str(index)+'-'+str(cap)+'-'
            print('shape',index,cap,B,int(params*cap*B/1024**2),'MiB',[(k,len(v)) for k,v in sets.items()],flush=True)
            st=Store(m,B,cap)
            try:
                dc=Decode(st,graphs and gd and not quick)
            except Exception as exc:
                print('graph fallback',type(exc).__name__,str(exc)[:155],flush=True)
                dc=Decode(st,False)
            for batch0 in range(0,max(len(l) for l in sets.values()),B):
                for (task,split),allrows in sorted(sets.items()):
                    entries=allrows[batch0:batch0+B]
                    n=len(entries)
                    if n==0:continue
                    target=dest/(ident+task+'-'+split+'-'+str(batch0)+'.json.gz')
                    if target.exists():
                        old=json.loads(gzip.decompress(target.read_bytes()))
                        assert [i['sha'] for i in old['records']]==[i['sha'] for i in entries]
                        continue
                    rows=entries+[entries[-1]]*(B-n)
                    notes=dict(info,cap=cap,batch=B,dtype=dt,graph=dc.g is not None,verified=not verified,
                               arms=list(arms),caps=list(caps),tag=tag,shard=index,shards=N,padding=B-n)
                    tt=tic(m)
                    trace,meter=runpack(st,dc,tk,[q['tokens'] for q in rows],[q['choices'] for q in rows],task,
                         caps=caps,arms=arms,verify=not verified,record=not verified or quick)
                    notes['batch_s']=tic(m)-tt
                    notes['peak_mib']=int(t.cuda.max_memory_allocated(m.dev)/1024**2) if gd else None
                    assert save_batch(target,entries,trace[:n],task,meter,notes)==n
                    print('progress',index,task,batch0,n,round(notes['batch_s'],2),round(time.monotonic()-base,1),
                          'ended',sum(x[str(max(caps))]['ended'] for x in trace[:n]),flush=True)
                    verified=True
            del dc,st
            if gd:t.cuda.empty_cache()
        print('finished',index,'rows',len(jobs),round(time.monotonic()-base,1),flush=True)

def gpu_parts(index,root,dest,tag,groups,N,settings):
    job(root,dest,tag,groups,index,N,device='cuda:'+str(index),dt='fp16',**settings)

def launch(dest,tag,groups,root=None,**settings):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    root=Path(root) if root else Path(tempfile.mkdtemp(prefix='btdata-'))
    print('start',t.__version__,t.cuda.device_count(),tag,groups,settings,flush=True)
    gpus=t.cuda.device_count()
    if gpus:
        prepare(root,groups,tag)
        if gpus>1:
            t.multiprocessing.spawn(gpu_parts,nprocs=gpus,args=(root,dest,tag,groups,gpus,settings))
        else:gpu_parts(0,root,dest,tag,groups,1,settings)
    else:
        t.set_num_threads(2)
        job(root,dest,tag,groups,device='cpu',dt='fp32',**settings)
