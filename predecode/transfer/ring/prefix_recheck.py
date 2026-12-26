"""Re-implement all prefix schedules with FP64 NumPy and individually assembled contexts.

Only the reference model weights, IDs and outputs are shared. There is no packed
attention, no library softmax or masking, and no use of PyTorch in the replica.
The statistical checks below read raw per-token arrays directly.
"""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,csv
import numpy as np
from prefix_check import Small
import torch as t
import prefix
ROOT=Path('../data/prefix')
OUT=Path('results/ring/prefix')
DEPTHS=(7,8,9)
A={'agree':0,'accuracy':1,'nll':2,'kl':3}

def write(x,path):
    with (OUT/path).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=x[0]);writer.writeheader();writer.writerows(x)


class Separate:
    def __init__(self,m,ids):
        self.x=m.E[ids[0]].numpy().astype(float)
        self.w={k:v.numpy().astype(float) for k,v in m.w.items()}
        self.cs=m.cs[:len(self.x)].numpy().astype(float)
        self.sn=m.sn[:len(self.x)].numpy().astype(float)
        self.d=m.d;self.eps=m.eps

    def norm(self,x,name):
        return x/np.sqrt((x*x).mean(-1,keepdims=True)+self.eps)*self.w[name+'.weight']

    def rotate(self,v):
        x=v.reshape(len(v),-1,self.d)
        a,b=np.split(x,2,axis=-1)
        return np.concatenate([a*self.cs[:,None]-b*self.sn[:,None],a*self.sn[:,None]+b*self.cs[:,None]],2)

    def layer(self,z,j,deep=None,use_earliest=False,capture=None):
        root='model.layers.layers.'+str(j)+'.'
        def mat(name):return self.w[root+name+'.weight'].T
        y=self.norm(z,root+'input_layernorm')
        q=self.rotate(y@mat('self_attn.q_proj'))
        k=self.rotate(y@mat('self_attn.k_proj'))
        v=(y@mat('self_attn.v_proj')).reshape(k.shape)
        answer=[]
        for i in range(len(z)):
            # One query with a real array of i+1 positions. No masks or future keys.
            if i==0 or deep is None:key,value=k[:i+1],v[:i+1]
            else:
                start=int(use_earliest)
                key=np.concatenate([k[:start],deep[0][start:i],k[i:i+1]],0)
                value=np.concatenate([v[:start],deep[1][start:i],v[i:i+1]],0)
            assert len(key)==i+1==len(value)
            leaders=np.arange(q.shape[1])//(q.shape[1]//k.shape[1])
            score=np.sum(q[i]*key[:,leaders],axis=2)/math.sqrt(self.d)
            prob=np.exp(score-score.max(0))
            prob=prob/prob.sum(0)
            answer.append(np.sum(prob[:,:,None]*value[:,leaders],axis=0).ravel())
        att=np.stack(answer)@mat('self_attn.o_proj')
        z=z+att
        y=self.norm(z,root+'post_attention_layernorm')
        a=y@mat('mlp.gate_proj')
        g=a/(1+np.exp(-a))*(y@mat('mlp.up_proj'))
        mlp=g@mat('mlp.down_proj')
        if capture is not None:capture.append((att,z,g,mlp))
        z=z+mlp
        return z,(k,v)

    def all(self):
        z=[self.x];history=[]
        for l in range(20):
            x,pair=self.layer(z[-1],l%2)
            history.append(pair);z.append(x)
        result={'10_teacher':z[-1]}
        for k in DEPTHS:
            base=2*(10-k)
            for tag in ('p0','p1','p2','p4','p8','p16','p32','rest','late'):
                x=self.x.copy()
                if tag.startswith('p'):
                    n=int(tag[1:]);x[:n]=z[base][:n]
                for l in range(2*k):
                    old=history[base+l] if tag in ('rest','late') else None
                    x,_=self.layer(x,l%2,old,tag=='rest')
                result[f'{k}_{tag}']=x
        return {key:self.norm(z,'model.norm') for key,z in result.items()}


@t.inference_mode()
def models():
    t.set_num_threads(1);t.set_num_interop_threads(1)
    records=[]
    for seed,scale in ((20362,.45),(90210,.65),(53632,.85)):
        t.manual_seed(seed);m=Small(scale)
        ids=t.randint(0,len(m.E),(1,40))
        reference=prefix.inspect(m,ids,0,False)[0]
        own=Separate(m,ids).all()
        assert set(own)==set(reference) and len(own)==28
        for key,x in own.items():
            ref=reference[key][0].numpy().astype(float)
            err=np.linalg.norm(x-ref,axis=1)/np.linalg.norm(x,axis=1)
            assert np.max(err)<.0001,(seed,key,err.max())
            records.append(dict(seed=seed,setting=key,positions=len(x),
                                relative_max=err.max(),relative_mean=err.mean()))
        print('independent forward',seed,'max error',max(r['relative_max'] for r in records if r['seed']==seed),flush=True)
    write(records,'separate_forward.csv')


def scores():
    with (OUT/'effects.csv').open() as f:
        ref={(r['split'],int(r['k']),r['metric'],r['contrast']):r for r in csv.DictReader(f)
             if r['start']=='32' and r['end']=='127'}
    with (ROOT/'scores.csv').open() as f:raw=list(csv.DictReader(f))
    out=[];count=0
    for phase in ('validation','test_extra','news_extra'):
        with np.load(ROOT/f'{phase}.npz') as prev:inputs={k:prev[k].astype(float) for k in prev.files}
        for r in raw:
            if r['split']!=phase:continue
            u=inputs[r['k']+'_'+r['method']]
            for metric,j in A.items():
                scores=u[:,int(r['start']):int(r['end']),j].ravel()
                val=math.fsum(scores)/len(scores)*(100 if j<2 else 1)
                assert abs(float(r[metric])-val)<1.e-10
                count+=1
        for k in DEPTHS:
            modes={key.split('_')[1]:x for key,x in inputs.items() if key.startswith(f'{k}_')}
            assert np.array_equal(modes['rest'][:,0],modes['p0'][:,0])
            assert np.allclose(modes['rest'][:,1],modes['p0'][:,1],rtol=.00001,atol=.00001)
            for p in (1,2,4,8,16,32):
                assert np.allclose(modes[f'p{p}'][:,p],modes['late'][:,p],rtol=.00001,atol=.00001)
            if phase=='validation':continue
            for metric,j in (('nll',2),('kl',3)):
                def benefits(x):
                    a={name:x[name] for name in ('p0','p1','rest','late','p16')}
                    return {'single':a['p0']-a['p1'],'full':a['p0']-a['late'],
                            'missing':a['p1']-a['late'],'direct':a['rest']-a['late'],
                            'interaction':a['p1']+a['rest']-a['p0']-a['late'],
                            'margin90':.1*a['p0']+.9*a['late']-a['p1'],
                            'p16_over_p1':a['p1']-a['p16']}
                doc=[benefits({name:math.fsum(X[i,32:,j])/95 for name,X in modes.items()}) for i in range(48)]
                for tag in doc[0]:
                    x=[r[tag] for r in doc];num=sum(v>0 for v in x);den=sum(v!=0 for v in x)
                    center=math.fsum(x)/48
                    loo=[(math.fsum(x)-v)/47 for v in x]
                    mid=sorted(x)
                    signp=min(1.,sum(math.comb(den,i) for i in range(min(num,den-num)+1))/2**(den-1))
                    expected=ref[phase,k,metric,tag]
                    assert abs(center-float(expected['mean']))<1.e-12
                    assert int(expected['positive'])==num and abs(float(expected['sign_p'])-signp)<1.e-12
                    out.append(dict(split=phase,k=k,metric=metric,contrast=tag,mean=center,median=(mid[23]+mid[24])/2,
                                    positive=num,sign_p=signp,leave_one_min=min(loo),leave_one_max=max(loo)))
    assert count==1680 and len(out)==84
    write(out,'separate_scores.csv')
    print('independent score checks',count,'paired summaries',len(out),flush=True)


if __name__=='__main__':scores();models()
