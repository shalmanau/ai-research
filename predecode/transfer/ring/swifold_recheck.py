"""Independent scalar-score, selection, timing and FP64/SVD functional audit."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,csv,json,sys
import numpy as np
from prefix_recheck import Separate,Small
import torch as t
import swifold as sw
ROOT=Path('../data/swifold')
OUT=Path('results/ring/swifold')
K=(5,6,7,8)
A={'agree':0,'accuracy':1,'nll':2,'kl':3}
IDENTITIES={'g005':'projection','g05':'projection','g5':'projection',
            'mlp':'compact','dual':'compact','dual-global':'compact',
            'branch':'branches','branch-global':'branches','state':'reference',
            'bias':'reference','repeat':'reference','affine':'reference',
            'affine-global':'reference','path':'reference','ridge':'reference'}


def write(x,path):
    with (OUT/path).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=x[0]);writer.writeheader();writer.writerows(x)


class Tape(Separate):
    def states(self,k):
        self.z={};self.parts={}
        for style in ('bridge','start'):
            x=self.x.copy()
            if style=='start':x[0]=self.z['bridge'][10-k][0]
            self.z[style]=[x];self.parts[style]=[None]
            for i in range(10 if style=='bridge' else k):
                parts=[]
                for l in range(2):x,_=self.layer(x,l,capture=parts)
                self.z[style].append(x);self.parts[style].append(parts)

    def inputs(self,style,i,name):
        z=self.z[style];u,v=self.parts[style][i];p=name.split('-')[0]
        if p in ('state','repeat','bias'):return None
        if p in ('g005','g05','g5'):return v[2]
        if p=='ridge':return z[i]
        if p=='mlp':cols=[v[3]]
        if p=='dual':cols=[v[1],v[3]]
        if p=='branch':cols=[z[i],u[0],u[3],v[0],v[3]]
        if p=='affine':cols=[z[i],z[i]-z[i-1]]
        if p=='path':cols=[z[0]]+[z[j]-z[j-1] for j in range(1,i+1)]
        return np.stack(cols,-1)


def ls(X,Y,Z,penalty):
    # Solve augmented least squares with SVD rather than via normal equations.
    q=X.shape[1];r=1 if Y.ndim==1 else Y.shape[1]
    stacked=np.concatenate([X,np.sqrt(penalty)*np.eye(q)])
    targets=np.concatenate([Y.reshape(len(Y),-1),np.zeros((q,r))])
    coef=np.linalg.lstsq(stacked,targets,rcond=None)[0]
    return (Z.reshape(-1,q)@coef).reshape(Z.shape[:-1]+Y.shape[1:])


def replay(train,val,style,i,k,name,anchor='clock'):
    z=val.z[style]
    correction=train.z['bridge'][i+10-k][4:]-train.z[style][i][4:]
    base=correction.mean(0)
    if name=='state':delta=0
    elif name=='repeat':delta=(10-k)*(z[i]-z[i-1])
    elif name=='bias':delta=base
    else:
        F=train.inputs(style,i,name)[4:];mu=F.mean(0)
        X=F-mu;Y=correction-base;Z=val.inputs(style,i,name)-mu
        if X.ndim==2:
            alpha={'g005':.005,'g05':.05,'g5':.5,'ridge':.05}[name]
            delta=base+ls(X,Y,Z,alpha*np.sum(X**2)/len(X))
        elif name.endswith('-global'):
            flat=X.reshape(-1,X.shape[-1]);pen=.03*np.maximum(np.sum(flat**2,axis=0),1e-10)
            delta=base+ls(flat,Y.ravel(),Z,pen)
        else:
            pen=.03*np.maximum(np.sum(X**2,axis=0),1e-10)
            cols=[ls(X[:,j],Y[:,j],Z[:,j],pen[j]) for j in range(X.shape[1])]
            delta=base+np.stack(cols,-1)
    x=z[i]+delta
    if anchor=='clock':x[0]=val.z['bridge'][i+10-k][0]
    if anchor=='keep':x[0]=z[i][0]
    for _ in range(k-i):
        for l in range(2):x,_=val.layer(x,l)
    return x


@t.inference_mode()
def models():
    t.set_num_threads(1);t.set_num_interop_threads(1)
    rows=[]
    for seed,scale,N in ((1731,.5,48),(90275,.67,28)):
        t.manual_seed(seed);m=Small(scale)
        u=t.randint(0,len(m.E),(1,N));v=t.randint(0,len(m.E),(1,17))
        train,val=Tape(m,u),Tape(m,v)
        for k in K:
            train.states(k);val.states(k)
            original,target,_=sw.prepare(m,u,k)
            test,_,first=sw.prepare(m,v,k)
            count=0
            for fam,rule in sw.grid(m,original,target,k):
                count+=1
                name=rule['method'];style=rule['style'];i=rule['i']
                assert IDENTITIES[name]==fam
                modes=('clock','keep','all') if (style,i,name)==('bridge',k-2,'g05') else ('clock',)
                for mode in modes:
                    expected=replay(train,val,style,i,k,name,mode)
                    y=sw.evaluate_rule(m,test,first,rule,mode)[0].numpy().astype(float)
                    err=np.max(np.linalg.norm(expected-y,axis=1)/np.linalg.norm(expected,axis=1))
                    assert np.isfinite(err) and err<.0005,(k,name,mode,err)
                    installed=None
                    if fam!='reference' and mode=='clock':
                        z=sw.Deploy(m,rule)(v)[0].numpy().astype(float)
                        installed=np.max(np.linalg.norm(expected-z,axis=1)/np.linalg.norm(expected,axis=1))
                        assert np.isfinite(installed) and installed<.0005,(k,name,installed)
                    rows.append(dict(seed=seed,n_train=N-4,k=k,method=name,style=style,i=i,mode=mode,
                                     forward_relative_max=err,deployed_relative_max=installed))
            assert count==75
            print('compared numpy / augmented least squares',seed,k,'worst',max(r['forward_relative_max'] for r in rows),flush=True)
    write(rows,'separate_forward.csv')


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def scores():
    m=json.loads((ROOT/'manifest.json').read_text())
    scalar=read(ROOT/'scores.csv')
    timing=read(ROOT/'timings.csv')
    reference={(r['split'],int(r['k']),r['left'],r['right']):r for r in read(OUT/'effects.csv')
               if r['start']=='4' and r['end']=='127'}
    count=0;rows=[]
    for k in K:
        sel=m['selection'][str(k)]
        # Recover candidates from the published names without using the saved family assignment.
        allowed={(style+'-'+str(i)+'-'+method):family for style in ('start','bridge')
                 for i in range(k-2,k+1) for method,family in IDENTITIES.items()
                 if style=='bridge' or method not in ('state','repeat','bias','affine','path')}
        assert len(allowed)==75 and allowed==sel['families']
        for run in range(7):
            times=[r for r in timing if int(r['k'])==k and int(r['trial'])==run]
            assert len(times)==7 and len({r['method'] for r in times})==7
        for split in ('validation','test_extra','news_extra'):
            with np.load(ROOT/f'{split}-{k}.npz') as raw:X={n:raw[n].astype(float) for n in raw.files}
            for r in scalar:
                if int(r['k'])!=k or r['split']!=split:continue
                for field,j in A.items():
                    z=X[r['method']][:,int(r['start']):int(r['end']),j].ravel()
                    a=math.fsum(z)/len(z)*(100 if j<2 else 1)
                    assert abs(a-float(r[field]))<1.e-10
                    count+=1
            if split=='validation':
                for family in set(allowed.values()):
                    ranked=[(math.fsum(X[n][:,4:,2].ravel()),n) for n,f in allowed.items() if f==family]
                    assert min(ranked)[1]==sel['best'][family]
                continue
            for pair,r in reference.items():
                if pair[:2]!=(split,k):continue
                a,b=pair[2:]
                for field,j in A.items():
                    seq=[math.fsum((x[4:,j]-y[4:,j]))/(127-4) for x,y in zip(X[a],X[b])]
                    v=np.asarray(seq)*(100 if j<2 else -1)
                    val=math.fsum(v)/48
                    assert abs(val-float(r[field+'_gain']))<1.e-10
                    loo=(v.sum()-v)/47
                    rec=dict(split=split,k=k,left=a,right=b,metric=field,gain=val,
                             median=np.median(v),n_positive=int((v>0).sum()),
                             leave_one_min=loo.min(),leave_one_max=loo.max())
                    rows.append(rec)
    assert count==4*4*2*(79+2*13) and len(rows)==len(reference)*4
    write(rows,'separate_scores.csv')
    print('independent checks',count,'paired summaries',len(rows),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    if '--scores-only' not in sys.argv:models()
    if '--models-only' not in sys.argv:scores()
