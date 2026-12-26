"""Eight conditional FFN-route interventions and two radial controls in the short AT pilot."""
from pathlib import Path
import numpy as np
import csv,sys,hashlib,os
OUT=Path(__file__).resolve().parent
os.chdir(OUT.parent)
sys.path.insert(0,str(OUT.parent/'native'))
import torch as t
import torch.nn.functional as F
from llama import Llama
from texts import tokens
from rates import addend
from dose import apply as shifted,expand
from test_cache import tiny
LABEL=[f'{i:03b}' for i in range(8)]+['direction','length']
TOP=[2640,3382,1995,3323]
def gate(m,x):
    s='model.layers.layers.0.'
    a=m.norm(x,s+'post_attention_layernorm')
    return F.silu(m.linear(a,s+'mlp.gate_proj'))*m.linear(a,s+'mlp.up_proj')
def ratio(x,y):
    return float((x-y).norm()/y.norm())
def apply(m,h,D,index):
    x=h+addend(m,h,0)
    y=t.cat([x[:,:1],x[:,1:]+D[None,None]],1)
    # First 8 rows use the pure route interventions, next two are the rotation/radius controls.
    mask=t.tensor([int(k[0]) for k in LABEL[:8]],device=x.device,dtype=t.bool)[:,None,None]
    rad=x.norm(dim=-1,keepdim=True)/y.norm(dim=-1,keepdim=True)
    state=t.cat([t.where(mask,y[:8],x[:8]),y[8:9]*rad[8:9],x[9:10]/rad[9:10]])
    a,b=gate(m,x[:8]),gate(m,y[:8])
    route=t.tensor([int(k[2]) for k in LABEL[:8]],device=x.device,dtype=t.bool)[:,None,None]
    mat=route.expand(8,1,a.shape[-1]).clone()
    mat[:,:,index]=t.tensor([int(k[1]) for k in LABEL[:8]],device=x.device,dtype=t.bool)[:,None,None]
    act=t.cat([t.where(mat,b,a),gate(m,state[8:])])
    x=state+m.linear(act,'model.layers.layers.0.mlp.down_proj').float()
    x=x+addend(m,x,2)
    return x+addend(m,x,3)
@t.inference_mode()
def controls(m,x,D,index):
    normal=m.step(x,None,0)
    alt=shifted(m,x,D[None])
    mode=apply(m,x.expand(10,-1,-1),D,index)
    e=[ratio(mode[:1],normal),ratio(mode[7:8],alt),ratio(mode[:,:1],normal[:,:1].expand(10,-1,-1))]
    print('one-step checks',m.D,e,flush=True)
    assert max(e)<.0002
@t.inference_mode()
def trial(m,ids,d,idx):
    z,_=m.trajectory(ids,12)
    controls(m,z[3],3*d,idx)
    use=slice(4,-1)
    y=ids[0,5:]
    tlog=m.unembed(m.exit(z[10])[0,use]).log_softmax(-1)
    teacher=tlog.argmax(-1)
    print('T',len(y),'full NLL',float(-tlog.gather(1,y[:,None]).mean()),flush=True)
    rows=[];obs=[]
    for factor,k in ((3,8),(-3,12)):
        h=z[3].expand(10,-1,-1)
        for i in range(3,k):
            h=apply(m,h,factor*d,idx) if i<6 else m.step(h,None,i)
        e0=ratio(m.exit(h[:1]),m.exit(z[k]))
        e1=ratio(m.exit(h[:,:1]),m.exit(z[k][:,:1]).expand(10,-1,-1))
        assert max(e0,e1)<.0003
        print('sweep',k,'checks',e0,e1,flush=True)
        for part in m.exit(h)[:,use].split(4):
            scores=m.unembed(part).log_softmax(-1)
            for logp in scores:
                best=logp.argmax(-1)
                v=t.stack([(tlog.exp()*(tlog-logp)).sum(-1),-logp.gather(1,y[:,None])[:,0],
                        (best==teacher).float(),(best==y).float()],-1)
                obs.append(v.cpu().numpy())
        means=np.stack(obs[-10:]).astype('d').mean(1)
        a,b=means[0],means[7]
        for mask,metrics in zip(LABEL,means):
            kl,nll,agree,acc=metrics
            rows.append(dict(beta=factor,k=k,mask=mask,kl=kl,nll=nll,agree=agree,accuracy=acc,
                      recovered=(a[0]-kl)/(a[0]-b[0]),nll_gain=a[1]-nll))
            print(mask,'kl %.5f nll %.5f fraction %.5f'%(kl,nll,rows[-1]['recovered']),flush=True)
    np.savez_compressed(OUT/'at-routes.npz',stats=np.stack(obs),labels=np.array(LABEL),beta=[3,-3],
        axes=np.array(['kl','nll','agree','accuracy']),
        input_sha=hashlib.sha256(ids.cpu().numpy().astype('<i8').tobytes()).hexdigest())
    with (OUT/'at-routes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    t.manual_seed(4783);t.set_num_threads(1)
    m=tiny();x=m.E[t.randint(0,len(m.E),(1,12))]
    controls(m,x,.1*t.randn(64),[0,1,7,111])
    if '--check' in sys.argv:return
    m=Llama('cpu')
    ids=t.tensor(tokens(m,'validation',1,48))
    raw=Path('reports/native/dose/dose.f32').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='a9e34368871879fee13f4e240c64449134d88bb8ace61fce5053329a6f1b9965'
    d=expand(m,t.tensor(np.frombuffer(raw,'<f4')))
    trial(m,ids,d,TOP)
if __name__=='__main__':main()
