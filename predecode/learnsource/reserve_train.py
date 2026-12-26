"""Small trainable controller for copying or broadening a class of first mentions."""
from reserve import *

@dataclass(frozen=True)
class Controller:
    arm:str='direct'
    group:str='near'
    train:str='path'
    delta:float=.003
    steps:int=80
    batch:int=32
    lr:float=.025
    margin:float=0.

def features(o):
    # Every feature is a function of the current left prefix.
    p=o['pmax']
    f=[np.log1p(o['mass']*100)/2,np.log(np.maximum(1.e-6,p))/2,
        np.log(np.maximum(1.e-6,o['pc']/p))/4,o['mark'].astype(float),
        np.log1p(o['gap'])/2,np.log1p(o['count']),
        o['point'],o['second'],o['g'],np.log1p(o['g']*100)/3,
        o['entropy']/3,o['mass']/(o['mass']+p)]
    return np.stack(f,axis=-1).clip(-4,4)

def convert(arr,arm,group,all_groups):
    o,y=split_replay(arr,arm)
    ids=all_groups[group].numpy() if group else np.array([],int)
    m=max(1,len(ids))
    h=lambda x:np.isin(x,ids).astype('float64')/m
    v=arr['length']
    valid=np.arange(T)[None,:]<v[:,None]
    obs=dict(feat=features(o),p=o['pmax'],pc=o['pc'],base=o['win'],cand=o['cand'],
        wn=h(o['win']),cn=h(o['cand']),winner=o[group+'_pick'] if group else o['win'],
        best=o['pmax']-o[group+'_delta']/m if group else o['pmax'],unit=np.full_like(o['g'],1./m if group else 0.))
    # Scores and labels are separate in order to audit the causal direction.
    labels=dict(p_true=y['p_true'],c_true=(o['cand']==y['true']).astype('float64'),
          n_true=y[group+'_true'] if group else np.zeros_like(y['p_true']),
          true=y['true'],valid=valid)
    return {k:t.as_tensor(a) for k,a in {**obs,**labels}.items()}

class Spend(nn.Module):
    def __init__(self,config,seed):
        super().__init__()
        self.config=config
        t.manual_seed(seed+31645)
        self.fixed=nn.Sequential(nn.Linear(12,20),nn.Tanh(),nn.Linear(20,3)).double()
        self.state=nn.Linear(3,3,bias=False).double()
        nn.init.zeros_(self.state.weight)
        with t.no_grad():
            self.fixed[-1].bias[:]=t.tensor([2.,-1.,-1.])
    def forward(self,b,mode=None,nogain=False,keep=False):
        a=self.config
        mode=mode or a.train
        static=self.fixed(b['feat'])
        B,W=b['p'].shape
        S=t.zeros(B,dtype=t.double)
        saved=[]
        objective=t.zeros_like(S)
        for i in range(W):
            avail=S+a.delta
            frac=(-t.expm1(-avail)).clamp(0,1.-1.e-12)
            gap=(b['p'][:,i]-b['pc'][:,i]).clamp_min(0.)
            penalty=t.log1p(gap)
            z=static[:,i]
            if a.train!='free':
                side=t.stack([frac,(avail-penalty).clamp(-1,1),
                         t.log1p(penalty/(avail+1.e-5)).clamp(0,5)],1)
                z=z+self.state(side)
            if not a.group:z=t.cat([z[:,:2],t.full_like(z[:,2:],-100.)],1)
            mix=z.softmax(1)
            if mode=='free':w=t.ones_like(S)
            elif mode=='clip':w=t.minimum(t.ones_like(S),frac/mix[:,1:].sum(1).clamp_min(1.e-15))
            else:w=frac
            copy=w*mix[:,1]
            novel=w*mix[:,2]
            base=1.-copy-novel
            # The top of the original softmax, the top in the uniform subset, and the
            # promoted copy exhaust all potentially winning tokens.
            logits=t.stack([base*b['p'][:,i]+novel*b['wn'][:,i]+copy*(b['base'][:,i]==b['cand'][:,i]),
                    base*b['best'][:,i]+novel*b['unit'][:,i]+copy*(b['winner'][:,i]==b['cand'][:,i]),
                    base*b['pc'][:,i]+novel*b['cn'][:,i]+copy],1)
            winner=logits.max(1).values
            # Observe this token only after all actions have been taken.
            p=b['p_true'][:,i]
            value=base*p+copy*b['c_true'][:,i]+novel*b['n_true'][:,i]
            gain=t.log(value.clamp_min(1.e-40)/p)
            live=b['valid'][:,i]
            cost=-gain
            if a.margin:
                margin=(winner.clamp_min(1.e-40).log()-value.clamp_min(1.e-40).log()).clamp_min(0.)
                cost=cost+a.margin*margin
            objective=objective+cost*live
            if nogain:
                # A nonnegative credit due to the novel expert is never used again.
                other=1.-copy+copy*b['c_true'][:,i]/p
                gain_spent=t.minimum(gain,t.log(other.clamp_min(1.e-40)))
            else:gain_spent=gain
            S=t.where(live,avail+gain_spent,S)
            if mode=='detach':S=S.detach()
            if keep:
                top=t.stack([b['base'][:,i],b['winner'][:,i],b['cand'][:,i]],1)
                pred=t.where(logits==winner[:,None],top,4096).min(1).values
                saved.append(t.stack([gain*live,pred==b['true'][:,i],copy,novel,S,
                            base-t.exp(-avail),pred.double()],1))
        return objective.mean(),t.stack(saved,1) if keep else None

def teach_gate(train,seed,cfg):
    t0=time.monotonic()
    head=Spend(cfg,seed)
    opt=t.optim.AdamW(head.parameters(),lr=cfg.lr,weight_decay=.01)
    rng=np.random.default_rng(seed+1791)
    n=len(train['p'])//2
    orders=np.concatenate([rng.permutation(n) for _ in range(math.ceil(cfg.steps*cfg.batch/(2*n)))])
    history=[]
    for j in range(cfg.steps):
        ix=orders[j*(cfg.batch//2):(j+1)*(cfg.batch//2)]
        both=np.r_[ix,ix+n]
        opt.zero_grad(set_to_none=True)
        loss,_=head(take(train,both))
        loss.backward()
        g=nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        history.append([j+1,float(loss.detach()),float(g)])
    stats=dict(seed=seed,config=asdict(cfg),parameters=sum(p.numel() for p in head.parameters()),
               order_hash=rowhash(orders[:cfg.steps*cfg.batch//2]),time=time.monotonic()-t0,
               peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,history=history,output=digest(head))
    print('training',cfg.arm,cfg.group,cfg.train,cfg.steps,cfg.margin,round(stats['time'],2),flush=True)
    return head.eval(),stats

@t.inference_mode()
def measure_gate(head,arr,observed,mode=None,nogain=False,trace=False):
    mode=mode or head.config.train
    _,seq=head(observed,mode,nogain,True)
    gain,hits,copy,novel,balance,solvency,pred=seq.numpy().transpose(2,0,1)
    d=head.config.delta
    valid=observed['valid'].numpy()
    base=observed['base'].numpy()==observed['true'].numpy()
    candidate=observed['c_true'].numpy()
    lengths=arr['length']
    prefix=-np.cumsum(gain,1)
    elapsed=np.cumsum(valid,1)
    idx=(np.arange(len(lengths)),lengths-1)
    if mode!='free':
        assert np.min(solvency)>-1.e-10
        assert np.min(balance)>-1.e-9
        assert (prefix<=d*elapsed+1.e-9).all()
    if not nogain:assert np.max(np.abs(prefix+balance-d*elapsed))<1.e-8
    out=dict(doc=arr['doc'],final=hits[idx],base=base[idx],final_cost=-gain[idx],
        path_cost=prefix[idx]/lengths,path_accuracy=(hits*valid).sum(1)/lengths,
        max_cost=(prefix/elapsed).max(1),worst=-gain.min(1),final_alpha=copy[idx],
        paid=((copy+novel)*valid).sum(1)/lengths,candidate=candidate[idx],
        left=balance[idx],max_error=np.full(len(base),float(max(0.,-np.min(solvency)))))
    if trace:out.update(prefix=prefix,alpha=copy,novel=novel,correct=hits*valid,base_correct=base*valid,pred=pred)
    return out

def train_pilot():
    seed=21713
    net=restored(seed,('direct','short-direct','largeDirect'))
    parts={k:replay(net,k,True) for k in ('train-pair','dev-alias','dev-clean','guard_dev')}
    full=[]
    for arm in ('direct','short-direct'):
        for group in ('','near'):
            data={k:convert(arr,arm,group,net[0].groups) for k,arr in parts.items()}
            for mode in ('path','detach','free'):
                for steps in (8,80):
                    cfg=Controller(arm,group,mode,steps=steps)
                    head,stats=teach_gate(data['train-pair'],seed,cfg)
                    name=f'p-{arm}-{group}-{mode}-{steps}'
                    write_json(REPLAY/(name+'.json'),stats)
                    policies=[(mode,False),('clip',False),('bayes',False)] if mode=='free' else [(mode,False)]
                    if group and mode=='path':policies.append((mode,True))
                    for how,nogain in policies:
                        row={**asdict(cfg),'deploy':how,'nogain':nogain}
                        for k in ('dev-alias','dev-clean','guard_dev'):
                            score=measure_gate(head,parts[k],data[k],how,nogain)
                            row[k]=float(score['final'].mean())
                            row[k+'-cost']=float(score['path_cost'].mean())
                            row[k+'-max']=float(score['max_cost'].max())
                        full.append(row)
                        print('controller',how,nogain,*[round(row[k],5) for k in
                           ('dev-alias','dev-clean','guard_dev-cost','guard_dev-max')],flush=True)
                    write_csv(REPLAY/'pilot-learned.csv',full)
if __name__=='__main__':train_pilot()
