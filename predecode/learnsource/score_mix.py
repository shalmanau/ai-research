"""One causal inference stream with five explicit 4096-way source distributions."""
from route_fit import *
from score_text import InferenceCore,full_prior

def inputs():
    path=CACHE/'segment-train.npz'
    if not path.exists():raise FileNotFoundError('Сначала выполните python -B count_table.py для восстановления входа частотной таблицы.')
    desc=json.loads((SEG/'material.json').read_text())
    with np.load(path,allow_pickle=False) as f:
        tokens=f['tokens'].copy()
    if sha(path)!=desc['train']['sha']:
        assert sha(SEG/'cases.csv')==desc['sha']
        with (SEG/'cases.csv').open() as f:
            rows=[r for r in csv.DictReader(f) if r['part']=='train']
        assert len(tokens)==len(rows)
        assert all(rowhash(x)==r['sha'] for x,r in zip(tokens,rows))
    return CountSource(tokens)

def read_weight(seed,head):
    directory=HERE/'speed' if head.startswith('fast-') else ROUTE
    records=json.loads((directory/f'models-{seed}.json').read_text())['models']
    key=head.replace('swap-','tiny-')
    fold=head[3:] if head.startswith('xc-') else None
    if fold is not None:key='full-'+fold+'-post'
    if key not in records or not head.startswith(('full-','fast-','swap-','xc-')):
        raise ValueError('Выберите full-*, fast-*, swap-* или xc-* с полной таблицей.')
    item=records[key]
    model=Mixer(item['arm'],seed)
    model.load_state_dict({k:t.tensor(v,dtype=t.double) for k,v in item['weights'].items()})
    assert digest(model)==item['sha']
    if fold is not None:
        # A leading feature of one makes this equivalent to shifting the source logits.
        intercept=json.loads((HERE/'speed'/f'bias-{seed}.json').read_text())[fold]['bias']
        with t.no_grad():model.w[:,0].add_(t.tensor(intercept,dtype=t.double))
    return model.eval()

class Stream:
    def __init__(self,seed,heads):
        self.core=InferenceCore(seed)
        self.networks=[read_weight(seed,key) for key in heads]
        self.counts=inputs()
        self.cfg=json.loads((SEG/f'selection-{seed}.json').read_text())
        self.columns=[QUERY.index(k) for k in CTX]
        self.history=[]
        self.latest=t.zeros(SOURCES,dtype=t.double)
        self.running=t.zeros_like(self.latest)
        self.hold=t.ones(len(heads),dtype=t.double)
        self.expected=None

    def support(self):
        row=[]
        for k in (1,2,3):
            if k>len(self.history):
                row.extend([0.,0.,0.]);continue
            key=0
            for token in self.history[-k:]:key=key*V+token
            _,n,c=self.counts.tables[k+1].query(np.array([key*V]))
            row.extend([float(np.log1p(n[0])/8.),float(c[0]/max(n[0],1)),float(n[0]>0)])
        return row

    @t.inference_mode()
    def predict(self,token):
        assert self.expected is None or self.expected==token
        self.history.append(token)
        assert 1<=len(self.history)<=T
        inp=t.tensor([self.history+[0]],dtype=t.long)
        current=features(self.core,inp,extra=(),dense=True)
        p=current['native'][0,-1]
        warm=p.pow(self.cfg['calibrated']['inv'])
        warm/=warm.sum()
        sources=[p,warm]
        for kind in CACHE_KEYS:
            if len(self.history)<2:
                sources.append(warm)
            else:
                q,_,_=double_policy(policies_fixed(visible_only(current),kind,1.,self.cfg['static'][kind]['scale']))
                dense=t.zeros_like(p).scatter_add_(0,inp[0,1:-1],q[0,-1,:-1])
                sources.append(dense)
        sources.append(full_prior(self.history,self.counts,dict(discount=.75,order=4)))
        self.sources=t.stack(sources)
        obs=current['query'][0,-1,self.columns].half().double().tolist()
        visible=[1.,*obs,(len(self.history)-1)/T,float(LEX[token]),float(PART[token]),float(CAP[token]),*self.support()]
        features_now=t.cat([t.tensor(visible,dtype=t.double),self.latest,self.running])
        assert features_now.numel()==len(FIELDS)+len(HISTORY)
        self.weights=t.stack([model(features_now) for model in self.networks])
        self.normal=self.weights@self.sources
        self.hold=self.hold*math.exp(-DELTA)
        self.protected=self.hold[:,None]*p+(1.-self.hold[:,None])*self.normal
        for array in (self.sources,self.normal,self.protected):
            assert (array.sum(-1)-1.).abs().max()<1.e-10 and array.min()>=0.
        return p,self.normal,self.protected,self.weights

    @t.inference_mode()
    def observe(self,token):
        self.expected=token
        values=self.sources[:,token]
        self.hold=self.hold*values[0]/self.protected[:,token]
        self.latest=(values/values.mean()).clamp(math.exp(-4.),math.exp(2.)).log()/2.
        self.running=.875*self.running+.125*self.latest

@t.inference_mode()
def run(seed,heads,tokens):
    stream=Stream(seed,heads)
    loss=t.zeros((len(heads),3),dtype=t.double)
    maximum=t.full((len(heads),),-t.inf,dtype=t.double)
    steps=[]
    for j in range(len(tokens)-1):
        p,q,r,weights=stream.predict(int(tokens[j]))
        y=int(tokens[j+1])
        stream.observe(y)
        loss-=t.stack([p[y].expand(len(heads)),q[:,y],r[:,y]],1).log()
        margin=(loss[:,2]-loss[:,0])/(j+1)
        assert margin.max()<=DELTA+1.e-10
        maximum=t.maximum(maximum,margin)
        if len(heads)==1:
            steps.append(dict(position=j+1,token=y,base=int(p.argmax()),plain=int(q[0].argmax()),
                safe=int(r[0].argmax()),safe_log_prob=float(r[0,y].log()),extra=float(margin[0]),
                weights=dict(zip(INPUTS,weights[0].tolist()))))
    return loss/(len(tokens)-1),maximum,steps

def check(part):
    records=[]
    for seed in SEEDS:
        heads=['full-book-post','full-window-post','full-random-post','full-book-nonlinear',
               'swap-book-post','fast-book-post','xc-book','xc-random','xc-window']
        tokens=load('segment-'+part,1)['tokens'][0]
        loss,peak,_=run(seed,heads,tokens)
        with np.load(HERE/'speed'/f'{part}-{seed}.npz') as prev:
            labels=prev['names'].tolist()
            for i,key in enumerate(heads):
                col=labels.index(key)
                basic=prev['plain'][labels.index('raw'),0]
                expected=np.array([basic,prev['plain'][col,0],prev['safe'][col,0],prev['worst'][col,0]])
                observed=np.r_[loss[i].numpy(),float(peak[i])]
                gap=float(np.max(np.abs(expected-observed)))
                assert gap<.0005,(part,seed,key,gap)
                records.append(dict(seed=seed,part=part,name=key,max_rebatch_error=gap,
                    plain=observed[1],safe=observed[2],max_cost=observed[3]))
    return records

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--seed',type=int,choices=SEEDS,default=21713)
    args.add_argument('--head',default='full-book-post')
    args.add_argument('--details',action='store_true')
    args.add_argument('--check',action='store_true')
    args.add_argument('--check-part',choices=('dev','books','wiki','stories','speed-prose','speed-wiki'),default='speed-prose')
    request=args.parse_args()
    if request.check:output=check(request.check_part)
    else:
        tokens=TOK.encode(sys.stdin.read().strip(),add_special_tokens=False).ids
        if not 2<=len(tokens)<=T+1:raise SystemExit('Нужен один фрагмент длиной от 2 до 97 BPE-токенов.')
        values,limit,detail=run(request.seed,[request.head],tokens)
        output=dict(seed=request.seed,head=request.head,n=len(tokens)-1,
            nll=dict(zip(('base','plain','safe'),values[0].tolist())),max_cost=float(limit[0]))
        if request.details:output['details']=detail
    print(json.dumps(output,indent=2,ensure_ascii=False))
