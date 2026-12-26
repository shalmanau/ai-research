"""One-position, fixed-horizon evaluation without query labels or reading the unroll count."""
from small import *
from lee import Lee
SOURCES['lee4']=('ml-ryanlee/ldepth-looped-4x4-1e18-d896','8850a46e5fad3e5a518390d3f400c9602cec28fb')
def infer(h,advance,end=40):
    a=[h]
    for _ in range(end):
        a.append(advance(a[-1]))
    z=t.stack(a);x=mag(z).cpu().numpy()
    assert x.shape==(41,32)
    b=np.median(x,axis=1)
    assert np.isfinite(b).all() and b.min()>0
    ratios=b[1:-1]/b[:-2]
    j=1+int(np.argmin(ratios));stop=j+1
    per=2+(x[1:-1]/x[:-2]).argmin(0)
    report=dict(predicted=stop,collapse=j,ratio=ratios[j-1],pass_gate=int(ratios[j-1]<=.75),
        first=int(per[0]),within_one=int((np.abs(per-stop)<=1).sum()),consistent=int((per==stop).sum()),
        median=np.median(per))
    return report,dict(norm=x,cos=F.cosine_similarity(z[1:],z[:-1],-1).cpu().numpy(),single=per)
@t.inference_mode()
def run(dest='reports/native/stopping',tags=('small','lee4','lee')):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    table=[]
    def evaluate(tag,E,advance):
        u=np.random.default_rng(8642).choice(len(E),32,replace=False)
        h=E[u]
        report,z=infer(h,advance)
        np.savez_compressed(dest/(tag+'.npz'),token=u,**z)
        table.append(dict(artifact=tag,**report))
        record(dest,table)
        print(tag,report,flush=True)
    if 'small' in tags:
        for path in SMALL_CHECKPOINTS:
            tag=Path(path).stem
            m=Fixed(local_tensors(path)['model'],tag)
            evaluate(tag,m.E,m.advance)
    for tag in ['lee4','lee']:
        if tag in tags:
            if tag=='lee4':
                assert sha(get('lee4','model.safetensors'))=='49aa1562331eeefe104c6af52d364e39a9f52715f3470151543b365f696d9a12'
            m=Lee(tag=tag)
            evaluate(tag,m.E,lambda h:m.step(h[:,None],None,0)[:,0])
if __name__=='__main__':t.set_num_threads(1);run()
