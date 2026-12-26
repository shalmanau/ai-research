"""Alignment of time axes in frozen hidden maps. Never generates audio or changes model weights."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','CLASSIFY_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,sys,resource,hashlib,zipfile,time,itertools
import numpy as np
import torch as t
from run import speech_data,CNN,SPEECH_SHA,SPEECH_URL,get
from internal import (norm,moments,precision,swaps,profile,means,squared,orient,index,inverse,
                      programs,make_address,elapsed,entropy,digest,OUT,SMOKEDIR,SEEDS,CUTS,BUDGET)
from spatial import address
t.set_num_threads(1)
SMOKE='--smoke' in sys.argv
BASE=SMOKEDIR if SMOKE else OUT
MODELS=Path('../data/classify')
MODES=('white','pink','time','frequency','red','real')
NREF=64 if SMOKE else 4096

def split_speakers(expected):
    source=get('speech.zip',SPEECH_URL,SPEECH_SHA)
    with zipfile.ZipFile(source) as f:
        names=sorted(z for z in f.namelist() if z.startswith('mini_speech_commands/') and z.endswith('.wav'))
    speakers=[z.split('/')[-1].split('_nohash_')[0] for z in names]
    ids=np.unique(speakers,return_inverse=True)[1]
    part=np.array([int(hashlib.sha256(v.encode()).hexdigest()[:8],16)%100 for v in speakers])
    cal=ids[(part>=70)&(part<80)];test=ids[part>=80]
    assert len(cal)==793 and len(test)==1823 and np.array_equal(expected,test)
    assert not set(cal)&set(test)
    rng=np.random.default_rng(198179);rows=[];pending=[]
    for speaker in rng.permutation(np.unique(cal)):
        pending.extend(np.flatnonzero(cal==speaker).tolist())
        if len(pending)>=16:rows.append(rng.permutation(pending)[:16]);pending=[]
    rows=np.stack(rows)
    groups=np.full(len(test),-1)
    for i,chunk in enumerate(np.array_split(rng.permutation(np.unique(test)),len(rows))):
        groups[np.isin(test,chunk)]=i
    assert np.min(groups)==0 and len(np.unique(groups))==len(rows)
    for j in np.unique(cal):
        assert np.any(cal[rows]==j,1).sum()<=1
    for j in np.unique(test):assert len(np.unique(groups[test==j]))==1
    return rows,groups,cal,test

def spectrum(mode,n):
    rng=np.random.default_rng(362723)
    a=np.fft.fftfreq(64)[:,None];b=np.fft.fftfreq(40)[None,:]
    if mode=='time':h=np.broadcast_to(abs(a),(64,40))
    elif mode=='frequency':h=np.broadcast_to(abs(b),(64,40))
    else:h=(a*a+b*b)**.5
    power={'white':0.,'pink':1.,'time':1.,'frequency':1.,'red':2.}[mode]
    filt=np.zeros_like(h);filt[h>0]=h[h>0]**(-power)
    filt=(filt/(filt**2).mean()**.5).astype('float32')
    chunks=[]
    for i in range(0,n,128):
        z=rng.standard_normal((min(n-i,128),64,40),dtype='float32')
        y=np.fft.ifft2(np.fft.fft2(z)*filt).real
        chunks.append(np.clip(y,-6.,6.).astype('float32'))
    return t.from_numpy(np.concatenate(chunks))
def network_features(net,x):
    v=x[:,None]
    for cut in CUTS:
        v=net.layers[cut-4:cut](v)
        yield cut,v.permute(0,2,3,1).contiguous().numpy()
def group_moments(x):
    # Input maps [groups, examples, time, frequency, channels]
    b,k,n,f,c=x.shape
    signal=x.transpose(0,1,3,2,4).reshape(b,k*f,n,c)
    return moments(signal)
def standardized(raw):
    c=(raw.shape[-1]-1)//2
    mu=raw[0,:-1,-1].reshape(2,c).mean(0)
    second=raw[0,:-1,:-1].diagonal().reshape(2,c).mean(0)
    inv=1/np.sqrt(np.maximum(second-mu*mu,0)+1.e-6)
    H=np.eye(2*c+1)
    H[:-1,:-1]=np.diag(np.tile(inv,2));H[:-1,-1]=np.tile(-mu*inv,2)
    return H@raw@H.T
def check_standard(x,m):
    b,k,n,f,c=x.shape
    z=x.transpose(0,1,3,2,4).reshape(b,k*f,n,c).astype('float64')
    assert np.allclose(moments(norm(z)),np.stack([standardized(u) for u in m]),atol=2.e-8)
def measure(net,inputs):
    result={4:0.,8:0.}
    for b in inputs.split(32):
        for cut,x in network_features(net,b):
            y=group_moments(x[None])
            if not isinstance(result[cut],np.ndarray):check_standard(x[None],y)
            result[cut]+=len(b)*y[0]
    return {cut:v/len(inputs) for cut,v in result.items()}
def prepare(nets,train):
    split=np.random.default_rng(1147).permutation(len(train))[:NREF]
    bank={(seed,cut):{} for seed in SEEDS for cut in CUTS};dur=[]
    for mode in MODES:
        tic=time.process_time_ns()
        x=train[t.from_numpy(split)] if mode=='real' else spectrum(mode,NREF)
        for seed,net in nets.items():
            tic_net=time.process_time_ns();m=measure(net,x)
            dur.append((seed,mode,elapsed(tic_net)))
            for cut,r in m.items():
                target=bank[(seed,cut)]
                target[mode]=standardized(r)
                if mode in ('white','pink','real'):target[mode+'-raw']=r
        print('template',mode,'CPU ms',round(elapsed(tic)),flush=True)
    for seed,other in (SEEDS,SEEDS[::-1]):
        for cut in CUTS:
            target=bank[(seed,cut)];target['other']=bank[(other,cut)]['pink']
            P=target['pink'];c=(P.shape[-1]-1)//2
            j=np.random.default_rng(5545+cut).permutation(c);ix=np.r_[j,j+c,2*c]
            target['channels']=P[:,ix][:,:,ix]
            np.savez_compressed(BASE/f'sound-template-{seed}-{cut}.npz',**target)
    return bank,np.asarray(dur)

def exact_line(signal,L):
    b,k,n,f,c=signal.shape
    x=signal.transpose(0,2,1,3,4).reshape(b,n,-1).astype(float)
    gram=x@x.transpose(0,2,1);ss=np.diagonal(gram,axis1=1,axis2=2)
    d=ss[:,None]+ss[:,:,None]-2*gram
    base=np.stack([address(order,np.zeros(L,int)) for order in itertools.permutations(range(L))])
    grid=(base[:,None,:]^np.arange(n)[None,:,None]).reshape(-1,n)
    grid=grid[grid[:,0]<grid[:,-1]]
    value=d[:,grid[:,1:],grid[:,:-1]].sum(-1)
    route=grid[value.argmin(1)]
    direct=np.take_along_axis(signal,route[:,None,:,None,None],axis=2).astype(float)
    assert np.allclose((np.diff(direct,axis=2)**2).sum((1,2,3,4)),value.min(1),rtol=1.e-8)
    return route
def classify(net,cut,x):
    z=t.from_numpy(np.ascontiguousarray(x)).permute(0,3,1,2)
    parts=[]
    for block in z.split(64):parts.append(net.head(net.layers[cut:](block)).softmax(-1))
    return t.cat(parts).numpy()
def line_orientation(net,cut,cal,first):
    b,k,n,f,c=cal.shape
    candidates=[first,first[:,::-1]]
    costs=[]
    for route in candidates:
        z=np.take_along_axis(cal,route[:,None,:,None,None],axis=2).reshape(-1,n,f,c)
        p=classify(net,cut,z).reshape(b,k,-1)
        costs.append(entropy(t.from_numpy(p)).mean(1).numpy())
    return np.stack(candidates,1)[np.arange(b),np.stack(costs,1).argmin(1)]
def assignments(cal,bank,net,cut,record):
    b,k,n,f,c=cal.shape;L=n.bit_length()-1
    got={'unadjusted':np.broadcast_to(np.arange(n),(b,n))}
    tic=time.process_time_ns()
    M=group_moments(cal);S=np.stack([standardized(z) for z in M])
    record('moments',tic)
    def both(key,U,V):got[key]=np.stack([inverse(*orient(a,r)) for a,r in zip(U,V)])
    for key,(A,K) in bank.items():
        tic=time.process_time_ns()
        y=M if key.endswith('-raw') else S
        q=np.stack([y,swaps(y)]).reshape(2*b,L,-1)
        scores=K.reshape(L,-1)@q.transpose(0,2,1)
        both(key,scores[:b],scores[b:]);record(key,tic)
        if key=='real-raw':
            fwd,rev=[squared(means(A),means(j)) for j in (M,swaps(M))]
            dist=squared(profile(A),profile(M))
            both('profile',dist+(fwd>rev),dist+(fwd<=rev))
    tic=time.process_time_ns()
    line=exact_line(cal,L);record('line',tic)
    got['line']=line
    tic=time.process_time_ns()
    got['line-entropy']=line_orientation(net,cut,cal,line);record('line-entropy',tic)
    return got
def evaluation(seed,net,cut,bank,cal,queries,labels,spk,rows,group,setup):
    g=len(rows);L=cal.shape[1].bit_length()-1
    assert cal.shape[1]==1<<L
    priors={name:(A,precision(A,False)) for name,A in bank.items()}
    draw=np.random.default_rng(373033+cut)
    permutations=np.stack([draw.permutation(L) for _ in range(g)])
    signs=draw.integers(2,size=(g,L))
    incoming=np.stack([index(q,r) for q,r in zip(permutations,signs)])
    elapsed_ops={};all_routes=[]
    for k in BUDGET:
        def clock(name,tic):
            tag=f'n{k}-{name}';elapsed_ops[tag]=elapsed_ops.get(tag,0.)+elapsed(tic)
        batch=[]
        for i in range(0,g,4):
            sl=slice(i,i+4)
            c=np.take_along_axis(cal[rows[sl,:k]],incoming[sl,None,:,None,None],2)
            result=assignments(c,priors,net,cut,clock);names=list(result)
            batch.append(np.stack([result[key] for key in names],1))
        all_routes.append(np.concatenate(batch))
    # No held-out query or target label has been inspected by the estimators.
    layout=np.stack(all_routes,1)
    orders,orientation=programs(layout)
    assert np.array_equal(make_address(orders,orientation),layout)
    original=classify(net,cut,queries)
    answers=np.empty((len(queries),len(BUDGET),len(names),8),dtype='float32')
    for i in range(g):
        ix=np.flatnonzero(group==i)
        active=queries[ix][:,incoming[i]]
        z,inv=np.unique(layout[i].reshape(-1,1<<L),axis=0,return_inverse=True)
        predictions=[]
        for row in z:predictions.append(classify(net,cut,active[:,row]))
        replies=np.stack(predictions,1)
        answers[ix]=replies[:,inv.reshape(len(BUDGET),len(names))]
    source=MODELS/f'tree-speech-{seed}'
    with np.load(source.with_suffix('.npz')) as file:
        assert np.array_equal(labels,file['labels'][:len(labels)])
        assert np.array_equal(original.argmax(1),file['pred_cnn'][:len(labels)])
    np.savez_compressed(BASE/f'sound-{seed}-{cut}.npz',permutations=permutations,signs=signs,rows=rows,groups=group,
                        calibration_speakers=spk[0],test_speakers=spk[1],labels=labels,original=original,
                        answers=answers,methods=names,programs=np.concatenate([orders,orientation],3).astype('int8'),
                        setup=setup,cost_names=list(elapsed_ops),cost_ms=list(elapsed_ops.values()),model_hash=digest(source.with_suffix('.pt')))
    print('saved seed',seed,'cut',cut,'groups',g,'commands',len(queries),'peak KiB',
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
@t.inference_mode()
def run():
    xtr,_,cal,xte,yte,speakers=speech_data()
    rows,group,calids,testids=split_speakers(speakers)
    print('groups',len(rows),'speakers',len(np.unique(calids)),len(np.unique(testids)),flush=True)
    if SMOKE:
        rows=rows[:3];group=np.arange(12)%3
        xte=xte[:12];yte=yte[:12];testids=testids[:12]
    nets={}
    for s in SEEDS:
        net=CNN(40,8,True)
        net.load_state_dict(t.load(MODELS/f'tree-speech-{s}.pt',map_location='cpu',weights_only=True)['cnn'])
        nets[s]=net.eval()
    if '--reuse' in sys.argv:
        bank={}
        for seed in SEEDS:
            for cut in CUTS:
                with np.load(BASE/f'sound-template-{seed}-{cut}.npz') as prev:bank[(seed,cut)]={k:prev[k] for k in prev.files}
        setup=np.array([])
    else:bank,setup=prepare(nets,xtr)
    del xtr
    for seed,net in nets.items():
        x=t.cat([cal,xte])
        for cut in CUTS:
            parts=[]
            for q in x.split(48):
                y=net.layers[:cut](q[:,None]).permute(0,2,3,1).contiguous()
                parts.append(y.numpy())
            full=np.concatenate(parts);del parts
            evaluation(seed,net,cut,bank[(seed,cut)],full[:len(cal)],full[len(cal):],yte.numpy(),
                       (calids,testids),rows,group,setup)
            del full
if __name__=='__main__':run()
