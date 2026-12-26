"""Interventions at the raw input to the frozen model, prior to all attention blocks."""
from jreader import *
def sources(m,n):
    x=encoded(m,'wiki',n)
    y=encoded(m,'random',n)
    u=encoded(m,'sber',n)
    rng=np.random.default_rng(2160)
    v=rng.permutation(u.reshape(-1)).reshape(u.shape)
    std=np.sqrt(np.square(m.E[y].astype('f')).mean())
    g=rng.standard_normal((*x.shape,m.D),dtype='f')*std
    return dict(wiki=x,random=y,sber=u,bag=v,gauss=g)
def run(dest,tag,n=48):
    tic=time.monotonic();m=Model(tag);layers=[m.L//2];ds=sources(m,n)
    manifest=[];dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    def record(mat,i):
        for (s,v),x in zip(ds.items(),np.split(mat,len(ds))):
            # The aligned-language traces for the same model exist in the PyTorch pipeline.
            keep=2 if s in ('wiki','sber') else n
            r=result(m,x[:keep],s,v[:keep],dest,i)
            manifest.append(r);print(s,i,x.shape,r['input'],round(time.monotonic()-tic,2),flush=True)
        (dest/(tag+'-manifest.json')).write_text(json.dumps(manifest,indent=2))
    arr=np.concatenate([m.E[v].astype('f') if v.ndim==2 else v for v in ds.values()])
    m.forward(arr,0,max(layers),bs=24,save=record,wanted=layers)
def main(dest):
    print('JAX',jax.__version__,jax.devices(),flush=True)
    for model in ['q05','sm']:
        run(dest,model)
    probe('qbase',dest,langs=['wiki','news','sber'])
if __name__=='__main__':main('data/jprobe')
