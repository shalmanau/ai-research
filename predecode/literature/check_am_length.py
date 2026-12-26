"""Length control for AM from existing aggregates. Reads only two local projection matrices.
This diagnostic does not read activation traces, access any evaluation texts, or fetch weights.
Run from project root. See am-length-design.md."""
from pathlib import Path
import os,json,csv
from hashlib import sha256
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
B=Path('reports/native/transmit')
OUT=Path(__file__).resolve().parent
M=Path('cache/native/LoopLM-Llama3Arch-2x10-Muon/model.safetensors')


def read_array(f,header,start,name):
    descriptor=header[name]
    a,b=descriptor['data_offsets']
    assert descriptor['shape']==[1536,1536]
    f.seek(start+a)
    data=f.read(b-a)
    kind=descriptor['dtype']
    print(name,kind,'sha256',sha256(data).hexdigest())
    if kind=='BF16':
        x=(np.frombuffer(data,dtype='<u2').astype('<u4')<<16).view('<f4')
    else:x=np.frombuffer(data,dtype={'F32':'<f4','F16':'<f2'}[kind])
    return x.astype('d').reshape(1536,12,128)


def length_adjust(p,n=24,m=128):
    # Bisection in bounded parameter a=1/(1+kappa).
    def mean(a,T):
        t=np.arange(4,T)
        y=a[...,None]
        return (y/(y+(1-y)*t)).mean(-1)
    lo=np.zeros_like(p)
    hi=np.ones_like(p)
    for _ in range(60):
        a=.5*(lo+hi)
        above=mean(a,n)>p
        hi=np.where(above,a,hi)
        lo=np.where(above,lo,a)
    np.testing.assert_allclose(mean(a,n),p,atol=1.e-12,rtol=0.)
    return mean(a,m)


def table(name):
    path=B/name
    print(name,'sha256',sha256(path.read_bytes()).hexdigest())
    with path.open() as file:return list(csv.DictReader(file))


def main():
    with np.load(B/'noise24.npz') as fixture:
        D,base,bias=(fixture[name].astype('d') for name in ('V','weight','bias'))
    estimate=length_adjust(base)
    with M.open('rb') as f:
        size=int.from_bytes(f.read(8),'little')
        assert 0<size<64*1024*1024
        header=json.loads(f.read(size))
        weights=np.stack([read_array(f,header,8+size,f'model.layers.layers.{i}.self_attn.o_proj.weight') for i in range(2)])
    W=np.einsum('tbhq,bmhq->tbhm',np.repeat(D,4,axis=2),weights,optimize=True)
    project=lambda p:np.einsum('tbh,tbhm->tbm',p,W)
    noise=project(base)
    rel=np.linalg.norm(noise-bias)/np.linalg.norm(bias)
    print(f"noise24_rel_diff={rel:.4g}")
    assert rel<1.e-5
    means=table('mass.csv')
    effects=table('effects.csv')
    key=lambda r:(int(r['step'])-4,int(r['block']))
    metrics=[]
    for tag in ('validation','train','noise','blank'):
        m=np.full_like(base,np.nan)
        energy=np.full_like(m[:,:,0],np.nan)
        coherence=energy.copy();err=energy.copy()
        for row in means:
            if row['tag']==tag:m[(*key(row),int(row['head']))]=float(row['mean'])
        for row in effects:
            if row['text']==tag:
                energy[key(row)]=float(row['energy'])**2
                coherence[key(row)]=float(row['coherent'])
                err[key(row)]=float(row['atten_err'])**2
        oracle=project(m)
        np.testing.assert_allclose((oracle**2).sum(-1)/energy,coherence,atol=5.e-6,rtol=1.e-6)
        for label,p in [('noise24',base),('length128',estimate),('matched',m)]:
            mse=energy*(1-coherence)+((project(p)-oracle)**2).sum(-1)
            if label=='noise24':
                np.testing.assert_allclose(mse/energy,err,atol=4.e-6,rtol=3.e-6)
            normalized=mse.sum()/energy.sum()
            discrepancy=((p-m)**2).mean()**.5
            print(f"{tag:10s} {label:9s} relative_SSE={normalized:.7f} mass_rmse={discrepancy:.7f}")
            for i,j in np.ndindex(energy.shape):
                metrics.append(dict(tag=tag,rule=label,step=i+4,block=j,energy2=energy[i,j],
                                    relative_sse=mse[i,j]/energy[i,j],mass_rmse=np.mean((p[i,j]-m[i,j])**2)**.5))
    with (OUT/'am-length.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=metrics[0].keys());w.writeheader();w.writerows(metrics)


if __name__=='__main__':main()
