"""BI. Measure the effect of neighboring tokens running at different speeds."""
from elastic import *
from train import digest,Path,Config,Decoder,dump,np,eval_dataset,time,json
import sys
def load(arm,seed=21713,root='data/learnloop',dev='cpu'):
    p=Path(root)/f'{arm}-{seed}'
    cfg=json.loads(p.with_suffix('.json').read_text())
    m=Decoder(Config(**cfg['config'])).eval()
    m.load_state_dict(t.load(p.with_suffix('.pt'),map_location='cpu',weights_only=True))
    assert digest(m)==cfg['result']
    return AD(m.to(dev),cfg['fixed'] or 6)
def budgets(name,K,R,T):
    assert T%4==0
    if name=='suffix':x=[K]*(3*T//4)+[R]*(T//4)
    elif name=='reverse':x=[R]*(3*T//4)+[K]*(T//4)
    elif name=='alternate':x=[K,R]*(T//2)
    elif name=='period':x=([K]*8+[R]*8)*(T//16)
    elif name=='quarter':x=[K,K,K,R]*(T//4)
    elif name=='before':x=[R,K,K,K]*(T//4)
    else:raise KeyError(name)
    return [x[0]]+x
def refs(ad,u,k,r,anchor):
    v=u[:,:-1]
    result={}
    for d in {k,r,ad.L}:
        z=ad.begin(v)
        for i in range(d):
            if anchor and i==1:z=z*multiplier(d,ad.L)
            z=ad.m.advance(z)
        result[d]=ad.logits(z).log_softmax(-1)
    return result
def teacher(reference,levels):
    return t.stack([reference[k][:,i] for i,k in enumerate(levels[1:])],dim=1)
METRICS=('nll','accuracy','agreement','kl','tv','native_kl','teacher_nll','native_nll')
def metrics(out,goal,ref,native):
    x=out.log_softmax(-1);p=x.exp();r=ref.exp()
    def ce(logp):return -logp.gather(2,goal.unsqueeze(-1))[:,:,0]
    return t.stack([ce(x),(x.argmax(-1)==goal).float(),(x.argmax(-1)==ref.argmax(-1)).float(),
                  (r*(ref-x)).sum(-1),.5*(r-p).abs().sum(-1),
                  (native.exp()*(native-x)).sum(-1),ce(ref),ce(native)],dim=-1)
def evaluate(net,u,levels,rule,scale):
    x=net.begin(u[:,:-1])
    if rule in ('clip','sync'):z=parallel(net,x,levels,rule,scale)
    else:z=sequential(net,x,levels,rule,scale)
    return net.logits(z)
@t.inference_mode()
def pilot():
    t.set_num_threads(1)
    val=np.load('cache/budget/pilot.npz')['val']
    data=eval_dataset(val,Config(),8,'cpu',steps=1,offset=0)
    rows=[];tic=time.monotonic()
    for arm in ['scale-mix','fixed-6','fixed-4','free-mix']:
        net=load(arm)
        K,R=3,9
        refs0=refs(net,data,K,R,arm=='scale-mix')
        for layout in ['suffix','reverse','period','alternate']:
            levels=budgets(layout,K,R,128)
            ref=teacher(refs0,levels) if arm=='scale-mix' else refs0[net.L]
            focus=np.arange(128)>=96 if layout in ('suffix','reverse') else np.ones(128,bool)
            systems=[(r,s) for s in [False,True] for r in ['clip','sync']]
            if layout!='alternate':
                systems+=[(r,True) for r in ('end','rescale','ordinary','linear','sync-nearest','sync-linear')]
            for rule,scale in systems:
                y=evaluate(net,data,levels,rule,scale)
                per=metrics(y,data[:,1:],ref,refs0[net.L]).cpu().numpy()
                assert np.isfinite(per).all()
                for subset in ('focus','all','cheap','dear'):
                    if subset=='focus':keep=focus
                    elif subset=='all':keep=np.ones(128,bool)
                    else:keep=(np.array(levels[1:])==(K if subset=='cheap' else R))
                    rows.append(dict(arm=arm,layout=layout,rule=rule,scale=int(scale),subset=subset,positions=int(keep.sum()*8),
                                     **dict(zip(METRICS,per[:,keep].mean(axis=(0,1),dtype='d')))))
            sel=[r for r in rows if r['layout']==layout and r['arm']==arm and r['subset']=='focus']
            print(arm,layout,round(time.monotonic()-tic,1),'native NLL',round(float(sel[0]['native_nll']),5),
                  'KL, NLL gain',*[r['rule']+str(r['scale'])+' '+str([round(float(r['kl']),4),round(float(r['teacher_nll']-r['nll']),4)]) for r in sel],flush=True)
            dump(Path('results/bi-pilot.csv'),rows)
if __name__=='__main__':pilot()
