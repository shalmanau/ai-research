"""Aggregate AQ path switches by text before any comparison across texts."""
from pathlib import Path
import numpy as np
import csv, sys
HERE=Path(__file__).resolve().parent
REPS,SEED=20000,58224

def load(tag):
    with np.load(HERE/f'aq-{tag}-paths.npz') as f:
        assert f['axes'].tolist()==['kl','nll','agree','accuracy']
        assert f['labels'].tolist()==[f'{i:03b}' for i in range(8)]+['teacher']
        pos=f['position'];stats=f['stats'].astype('d')
        assert stats.shape==(len(pos),9,pos.shape[1],4)
        assert np.isfinite(stats).all() and (stats[:,8,:,0]==0.).all()
    return pos,stats
def groups(tag):
    pos,stats=load(tag)
    ranges=[(4,127)]+([(1024,2047)] if tag=='pg' else [])
    for a,b in ranges:
        selected=((a<=pos)&(pos<b))
        n=selected.sum(1)
        assert np.all(n==n[0]) and n[0]==(123 if tag=='validation' else (32 if a==4 else 96))
        y=(stats*selected[:,None,:,None]).sum(2)/n[:,None,None]
        yield a,b,n[0],y
def games(j):
    # Positive is a gain. Last axis 0..7 are the assigned switch combinations.
    d=j[...,6]-j[...,0]
    r=j[...,1]-j[...,0]
    v=j[...,2]-j[...,0]
    g=j[...,7]-j[...,0]
    ret={'gain':g,'direct':d,'relay':r,'value_only':v,'interaction':g-d-r,
            'phi_direct':(d-r+g)/2,'phi_relay':(r-d+g)/2}
    for idx,tag in [(4,'phi_K'),(2,'phi_V'),(1,'phi_R')]:
        u=0.
        for m in range(8):
            if m&idx:continue
            u+=(j[...,m+idx]-j[...,m])*(1/6 if m.bit_count()==1 else 1/3)
        ret[tag]=u
    assert np.allclose(ret['phi_R']+ret['phi_K']+ret['phi_V'],g)
    assert np.allclose(ret['phi_direct']+ret['phi_relay'],g)
    return ret
def save(path,items):
    with open(path,'w') as f:
        wr=csv.DictWriter(f,fieldnames=items[0])
        wr.writeheader()
        wr.writerows(items)
def analyse(tag):
    rows=[];effects=[];units=[]
    for a,b,n,z in groups(tag):
        meta=dict(tag=tag,left=a,right=b,books=len(z),targets_per_text=n)
        print(tag,a,b,len(z),n,'| KL NLL agreement accuracy')
        for idx,(kl,nll,agree,acc) in enumerate(z.mean(0)):
            code=f'{idx:03b}' if idx<8 else 'teacher'
            row=dict(**meta,mode=code,kl=kl,nll=nll,agree=agree,accuracy=acc)
            rows.append(row)
            print(code,'%.6f %.6f %.5f %.5f'%(kl,nll,agree,acc))
        for index,u in enumerate(z):
            for idx,(kl,nll,agree,acc) in enumerate(u):
                units.append(dict(**meta,index=index,mode=(f'{idx:03b}' if idx<8 else 'teacher'),
                                  kl=kl,nll=nll,agree=agree,accuracy=acc))
        choice=np.random.default_rng(SEED).integers(0,len(z),(REPS,len(z)))
        for met,sign,i in [('kl',-1,0),('nll',-1,1),('agree',1,2),('accuracy',1,3)]:
            q=z[:,:8,i]*sign
            y=q.mean(0)
            t=games(y)
            u=games(q[choice].mean(1))
            den=u['gain'];valid=den>0
            for key in t:
                val=t[key]
                lo,hi=np.quantile(u[key],[.025,.975])
                if met=='kl' and valid.any() and t['gain']>0:
                    rel=val/t['gain']
                    rlo,rhi=np.quantile(u[key][valid]/den[valid],[.025,.975])
                else:rel=rlo=rhi=''
                if met=='kl':
                    print(key,round(val,5),'fraction',round(rel,5) if rel!='' else '-',
                          [round(c,4) for c in (rlo,rhi)] if rel!='' else '',
                          'G<=0',int((~valid).sum()))
                if met=='nll' and key in ('gain','direct','relay','value_only'):
                    print('NLL improvement',key,round(val,5),[round(lo,4),round(hi,4)])
                effects.append(dict(**meta,metric=met,contrast=key,improvement=val,low=lo,high=hi,
                                   fraction=rel,fraction_low=rlo,fraction_high=rhi,denominator_nonpositive=int((~valid).sum())))
    save(HERE/f'aq-{tag}-table.csv',rows)
    save(HERE/f'aq-{tag}-effects.csv',effects)
    save(HERE/f'aq-{tag}-units.csv',units)
if __name__=='__main__':
    for tag in sys.argv[1:] or ['validation','pg']:analyse(tag)
