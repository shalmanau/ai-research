"""Prefix-by-prefix scoring of a local line, with no training text needed for the default head."""
from streaming_check import Live
from segment_fit import *
from ngram import CountSource

class InferenceCore:
    """The same decoder path, omitting the input perturbation calibration of earlier pilots."""
    def __init__(self,seed):
        self.seed=seed
        self.m=Decoder(Config())
        base=AD/f'fixed-4-{seed}'
        self.m.load_state_dict(t.load(base.with_suffix('.pt'),map_location='cpu',weights_only=True))
        self.m.eval().requires_grad_(False)
        self.block=self.m.blocks[1]
        assert digest(self.m)==json.loads((SEG/f'fit-time-{seed}.json').read_text())['digest']
    def before(self,x):return Core.before(self,x)

def full_prior(history,table,cfg):
    """Expand an n-gram conditional to its complete distribution, before observing the token."""
    out=table.total/table.total.sum()
    d=cfg['discount']
    for k in range(2,min(cfg['order'],len(history)+1)+1):
        prefix=0
        for item in history[1-k:]:prefix=prefix*V+int(item)
        keys=np.arange(V)+prefix*V
        counts,totals,distinct=table.tables[k].query(keys)
        n=totals[0]
        if n:out=((counts-d).clip(min=0.)+d*distinct[0]*out)/n
    assert abs(out.sum()-1.)<2.e-12
    return t.from_numpy(out)

class Session:
    def __init__(self,seed,name):
        self.core=InferenceCore(seed)
        choices,nets,counts=load_systems(seed,SEG)
        if name not in nets:raise ValueError('Укажите имя обученной головы из файла models для данного старта.')
        self.net=nets[name];self.name=name
        self.table=None
        key=name.split('-')[0]
        if key in SOURCE_SIZES:
            path=CACHE/'segment-train.npz'
            if not path.exists():raise FileNotFoundError('Для частот n-грамм нужен cache/segment-train.npz после основного опыта.')
            assert sha(path)==json.loads((SEG/'material.json').read_text())['train']['sha']
            self.table=CountSource(load('segment-train',SOURCE_SIZES[key])['tokens'])
        elif key=='counts':key='unigram1280'
        else:key='calibrated'
        self.cfg=choices[key]
        self.counts=counts[1280]
        self.live=Live(1)
        self.history=[]
    @t.inference_mode()
    def predict(self,token):
        self.history.append(token)
        if len(self.history)>T:raise ValueError('Максимальный контекст равен 96 BPE-токенам.')
        values=t.tensor([self.history+[0]],dtype=t.long)
        features_now=features(self.core,values,extra=(),dense=True)
        if self.name.endswith('substring'):
            n=len(self.history)
            features_now['width']=t.where(features_now['width']>0,DIST[:n,:n].clamp(1,L).byte()[None],0)
        q,g,f=double_policy(self.net(**visible_only(features_now)))
        p=features_now['native'][:,-1]
        bg=p.pow(self.cfg['inv'])
        bg/=bg.sum(-1,keepdim=True)
        if self.cfg['rate']:
            prior=full_prior(self.history,self.table,self.cfg) if self.table else self.counts/self.counts.sum()
            bg=(1.-self.cfg['rate'])*bg+self.cfg['rate']*prior
        visible=values[:,1:-1]
        out=self.live.predict(p,bg,visible,q[:,-1,:-1],g[:,-1],f[:,-1,:-1],features_now['width'][:,-1,:-1])
        return p[0],out[0]
    @t.inference_mode()
    def observe(self,token):return self.live.observe(t.tensor([token]))[0]

@t.inference_mode()
def run(session,tokens):
    loss=base=maximum=0.
    details=[]
    for j in range(len(tokens)-1):
        p,r=session.predict(tokens[j])
        pred=int(r.argmax());old=int(p.argmax())
        target=tokens[j+1]
        lp=float(p[target].log())
        lr=float(session.observe(target).log())
        base-=lp;loss-=lr
        excess=(loss-base)/(j+1)
        assert excess<=DELTA+1.e-9
        maximum=max(maximum,excess)
        details.append(dict(position=j+1,token=int(target),pred=pred,native_pred=old,
                            log_prob=lr,native_log_prob=lp,extra=excess))
    n=len(details)
    return dict(n=n,head=session.name,nll=loss/n,base_nll=base/n,worst_positive_prefix=maximum,
          correct=sum(row['pred']==row['token'] for row in details),details=details)

def compare(seed,head,tokens):
    live=Session(seed,head)
    observed=run(live,tokens)
    b=features(live.core,t.tensor([tokens]),extra=(live.cfg['power'],))
    if live.table:
        test=live.table.scores(np.array([tokens]))
        b[live.cfg['table']]=t.from_numpy(test[live.cfg['order'],live.cfg['discount']])
    else:b['unigram']=prior_prob(b['y'],live.counts)
    policy=live.net(**visible_only(b))
    _,path=score_paths(b,policy,background(b,live.cfg))
    err=np.max(np.abs(path[0].diff().numpy()-[r['log_prob'] for r in observed['details']]))
    assert err<.005,err
    observed.pop('details')
    return dict(seed=seed,max_rebatch_error=float(err),**observed)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--seed',type=int,choices=SEEDS,default=21713)
    args.add_argument('--head',default='post-tiny-hybrid')
    args.add_argument('--details',action='store_true')
    args.add_argument('--check',action='store_true')
    cfg=args.parse_args()
    if cfg.check:
        sample='The editor called Martin after lunch. A letter was missing. When the door opened, Martin came in with a box of letters.'
        tokens=TOK.encode(sample,add_special_tokens=False).ids
        rows=[compare(cfg.seed,head,tokens) for head in ('post-tiny-hybrid','counts-hybrid','full-residual-dual')]
        if (CACHE/'segment-train.npz').exists():
            for head in ('local-tiny-post-hybrid','corpus-full-residual-dual'):
                rows.append(compare(cfg.seed,head,tokens))
        print(json.dumps(rows,ensure_ascii=False,indent=2))
    else:
        tokens=TOK.encode(sys.stdin.read().strip(),add_special_tokens=False).ids
        if not 2<=len(tokens)<=T+1:raise SystemExit('Нужен один фрагмент длиной от 2 до 97 BPE-токенов.')
        out=run(Session(cfg.seed,cfg.head),tokens)
        if not cfg.details:out.pop('details')
        print(json.dumps(out,ensure_ascii=False,indent=2))
