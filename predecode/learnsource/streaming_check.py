"""Generate all 4096 token probabilities before revealing each label. No LCP or future input."""
from segment_fit import *

NAMES_STREAM=('full-token','full-hybrid','full-residual-dual','counts-hybrid','post-tiny-hybrid')

class Live:
    """Posterior over uncommitted choices and pending deterministic copies."""
    def __init__(self,n,protect=True):
        self.stay=math.exp(-DELTA) if protect else 0.
        self.base=t.full((n,),float(protect),dtype=t.float64)
        self.ready=1.-self.base
        self.pending=t.zeros((n,0,L),dtype=t.float64)
        self.staged=None
    def predict(self,p,bg,values,q,g,f,width):
        assert self.staged is None
        assert values.shape==q.shape==f.shape==width.shape==self.pending.shape[:-1]
        assert (g>=0).all() and (g<=1).all()
        if values.shape[1]:
            assert (width>=1).all()
            assert (width<=t.arange(values.shape[1],0,-1)).all()
            assert (q.sum(1)-1.).abs().max()<1.e-10
        else:assert not g.any()
        inactive=self.stay*self.base
        active=self.ready+(1.-self.stay)*self.base
        one=inactive[:,None]*p
        fresh=active[:,None]*(1.-g[:,None])*bg
        amount=active[:,None]*g[:,None]*q
        force=self.pending.scatter_add(2,(width.long()-1)[:,:,None],(amount*f)[:,:,None])
        force[:,:,0]+=amount*(1.-f)
        out=(one+fresh).scatter_add(1,values,force.sum(-1))
        assert (out.sum(-1)-1.).abs().max()<1.e-9
        assert (out>=one).all() and (out>=0.).all()
        self.staged=one,fresh,force,values,out
        return out
    def observe(self,y):
        assert self.staged is not None
        one,fresh,force,values,out=self.staged
        self.staged=None
        ix=t.arange(len(y))
        likelihood=out[ix,y]
        assert (likelihood>0.).all()
        self.base=one[ix,y]/likelihood
        posterior=force*(values==y[:,None])[:,:,None]/likelihood[:,None,None]
        self.ready=fresh[ix,y]/likelihood+posterior[:,:,0].sum(-1)
        self.pending=F.pad(posterior[:,:,1:],(0,1,1,0))
        assert (self.base+self.ready+self.pending.sum((1,2))-1.).abs().max()<1.e-9
        return likelihood

def base_table(p,prior,cfg):
    b=p.pow(cfg['inv'])
    b=b/b.sum(-1,keepdim=True)
    return (1.-cfg['rate'])*b+cfg['rate']*prior/prior.sum()

@t.inference_mode()
def run_stream(c,tokens,system,prior,cfg,standalone=False,cached=None):
    """The standalone path feeds only tokens observed so far to the frozen decoder."""
    net=system
    live=Live(len(tokens))
    log=[]
    if not standalone:
        b=features(c,tokens,extra=(cfg['power'],),dense=True) if cached is None else cached
        policy=double_policy(net(**visible_only(b)))
        b['unigram']=prior_prob(b['y'],prior)
        _,expected=score_paths(b,policy,background(b,cfg))
    for tick in range(tokens.shape[1]-1):
        if standalone:
            # The final zero is a dummy target, never an input or a true continuation.
            prefix=F.pad(tokens[:,:tick+1],(0,1))
            b=features(c,prefix,extra=(),dense=True)
            policy=double_policy(net(**visible_only(b)))
        q,g,f=policy
        source=tokens[:,1:tick+1]
        p=b['native'][:,tick]
        bg=base_table(p,prior,cfg)
        out=live.predict(p,bg,source,q[:,tick,:tick],g[:,tick],f[:,tick,:tick],b['width'][:,tick,:tick])
        guess=out.argmax(1)
        # First use of the token being scored by this filtering implementation.
        label=tokens[:,tick+1]
        actual=live.observe(label)
        original=p.gather(1,label[:,None])[:,0]
        log.append(t.stack([actual.log(),original.log(),(guess==label).double(),
                            (p.argmax(1)==label).double(),(p.argmax(1)!=guess).double()],1))
    records=t.stack(log,1)
    if not standalone:
        diff=(records[:,:,0].cumsum(1)-expected[:,1:]).abs().max()
        assert float(diff)<1.e-8,diff
        return records,float(diff)
    return records,0.

@t.inference_mode()
def check(seed,n):
    c=Core(seed)
    chosen,nets,counts=load_systems(seed,SEG)
    prior=counts[1280]
    stats=[]
    for part in ('books','wiki','stories'):
        tokens=t.from_numpy(load('segment-'+part,n)['tokens']).long()
        with np.load(SEG/f'{part}-{seed}.npz') as raw:
            names=raw['systems'].tolist()
            saved=raw['safe'][:,:n].copy()
        grouped={}
        for start in range(0,n,6):
            current=tokens[start:start+6]
            # Share the underlying model pass across all dense audits.
            b=features(c,current,extra=(chosen['calibrated']['power'],chosen['unigram1280']['power']),dense=True)
            b['unigram']=prior_prob(b['y'],prior)
            for tag in NAMES_STREAM:
                cfg=chosen['unigram1280'] if tag.startswith('counts-') else chosen['calibrated']
                results,err=run_stream(c,current,nets[tag],prior,cfg,cached=b)
                grouped.setdefault(tag,[]).append((results.numpy(),err))
            del b
        archive={}
        for tag,group in grouped.items():
            traces=np.concatenate([v for v,_ in group])
            maximum=max(e for _,e in group)
            lp,base,correct,was,changed=traces.transpose(2,0,1)
            extra=(base-lp).cumsum(1)/np.arange(1,T+1)
            assert extra.max()<=DELTA+1.e-9
            loss=-lp.mean(1)
            # Rebatching the last few rows in a partial batch can perturb the underlying decoder.
            stale=float(np.max(np.abs(loss-saved[names.index(tag)])))
            assert stale<2.e-4
            stats.append(dict(part=part,seed=seed,name=tag,rows=n,dense_tokens=int(lp.size),
                  probability_error=maximum,archive_error=stale,worst_prefix=float(extra.max()),
                  accuracy=float(correct.mean()),base_accuracy=float(was.mean()),
                  change=float(changed.mean()),nll=float(loss.mean())))
            archive[tag]=np.stack([loss,correct.mean(1),was.mean(1),changed.mean(1),extra.max(1)],1)
        np.savez_compressed(SEG/f'stream-{part}-{seed}.npz',systems=np.asarray(list(archive)),
                           values=np.stack(list(archive.values())))
        print('stream',part,seed,'n',n,'max error',max(r['probability_error'] for r in stats),peak(),flush=True)
        if part=='books':
            standalone,_=run_stream(c,tokens[:1],nets['post-tiny-hybrid'],prior,chosen['calibrated'],True)
            parallel,_=run_stream(c,tokens[:1],nets['post-tiny-hybrid'],prior,chosen['calibrated'])
            delta=(standalone[:,:,:2]-parallel[:,:,:2]).abs()
            assert float(delta.max())<.005,float(delta.max())
            standalone_max=float(delta.max())
            tie_changes=int((standalone[:,:,2]!=parallel[:,:,2]).sum())
            print('prefix-only comparison',seed,standalone_max,tie_changes,flush=True)
    for row in stats:
        row.update(standalone_error=standalone_max,standalone_hit_differences=tie_changes)
    return stats

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--rows',type=int,default=60)
    chosen=args.parse_args()
    records=[]
    for s in SEEDS:
        records.extend(check(s,chosen.rows))
        rows(SEG/'stream.csv',records)
