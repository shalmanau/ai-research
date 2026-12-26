"""One fixed replacement of rare-token rows using estimated source-response directions."""
from terminal_eval import *
import itertools

def orthogonal_tags(seed):
    a=t.ones(1,1)
    while a.shape[0]<512:a=t.cat([t.cat([a,a],1),t.cat([a,-a],1)],0)
    g=t.Generator().manual_seed(seed+2231)
    a=a[t.randperm(512,generator=g)][:,t.randperm(511,generator=g)[:384]+1]
    a*=t.empty(384).bernoulli_(.5,generator=g)*2-1
    assert (a.sum(0)==0).all() and (a.T@a==512*t.eye(384)).all()
    return a

@t.inference_mode()
def responses(c,folder,n=128):
    assert 512%n==0
    seed=c.seed
    x=tensorize(load('train',n))
    tags=orthogonal_tags(seed)
    y=[]
    start=time.monotonic()
    eps=.10
    for j in range(0,512,8):
        ix=t.arange(j,j+8)%n
        b=take(x,ix)
        r=t.zeros(8,T,192)
        r[t.arange(8),b['src']]=tags[j:j+8,:192]
        r[t.arange(8),b['dst']]=tags[j:j+8,192:]
        h=c.base(b['x'].repeat(2,1),t.cat([r,-r])*eps)
        post=c.m.last(takeh(h,b['len'].repeat(2)-1))
        v,w=post.chunk(2)
        y.append((v-w)/(2*eps))
        if (j+8)%128==0:print('probes',j+8,round(time.monotonic()-start,1),flush=True)
    y=t.cat(y)
    src,other=(y.T.double()@tags.double()/512).chunk(2,dim=1)
    shuffled=t.randint(2,(n,),generator=t.Generator().manual_seed(4477)).repeat(512//n).bool()
    scram=t.where(shuffled[:,None],tags[:,:192],tags[:,192:])
    noise=y.T.double()@scram.double()/512
    np.savez_compressed(folder/'responses.npz',seed=seed,epsilon=eps,docs=x['doc'].numpy(),y=y.numpy(),
                        source=src.numpy(),other=other.numpy(),shuffled=noise.numpy())
    return src,other,noise

def load_responses(folder):
    with np.load(folder/'responses.npz') as r:return tuple(t.from_numpy(r[k]) for k in ('source','other','shuffled'))

def directions(m,which):
    if which=='eig':
        values,basis=t.linalg.eigh((m+m.T)/2)
        arrays=(basis.flip(1),)*2
    else:
        left,values,right=t.linalg.svd(m)
        arrays=(right.T,left)
    a,b=arrays
    sign=t.sign(a[a.abs().argmax(0),t.arange(a.shape[1])])
    return a*sign,b*sign

class Codes:
    def __init__(self,c,maps,pool):
        self.c=c
        self.pool=pool
        self.w=c.m.embedding.weight.detach().double()
        self.rows=t.tensor(POOL[pool])
        self.k=len(self.rows)
        d=load('train',128)
        counts=np.bincount(d['x'][d['mask']].ravel(),minlength=V)
        self.ranked=[t.tensor(sorted(row,key=lambda num:(-counts[num],num))) for row in NAMES['train']]
        top=t.stack(self.ranked)
        self.means={
            'mean':self.w[top].mean(1),
            'top':self.w[top[:,:3]].mean(1),
            'one':self.w[top[:,0]]}
        self.gender=t.tensor([GENDER[int(v)] for v in self.rows])
        dist=(self.w[top]-self.means['mean'][:,None,:]).flatten(0,1)
        self.radius=float(dist.norm(dim=1).median())
        wc=self.w[self.rows]
        self.resid=wc-t.stack([wc[self.gender==group].mean(0) for group in range(2)])[self.gender]
        self.resid=F.normalize(self.resid)
        g=t.Generator().manual_seed(5213)
        centering=t.eye(self.k,dtype=t.double)-1/self.k
        frame=t.linalg.qr(centering[:,:-1]).Q
        rotation=t.linalg.qr(t.randn(self.k-1,self.k-1,dtype=t.double,generator=g)).Q
        self.simplex=(frame@rotation)*math.sqrt(self.k/(self.k-1))
        assert t.max(t.abs(self.simplex@self.simplex.T-(t.eye(self.k)*self.k-1)/(self.k-1)))<1e-6
        random=t.linalg.qr(t.randn(192,192,dtype=t.double,generator=g)).Q
        src,other,sch=maps
        self.axes={'random':(random,random),'pca':directions(dist.T@dist,'eig')}
        for mode,mat in [('source',src),('diff',src-other),('sum',src+other),('wrong',other),('scrambled',sch)]:
            for method in ('eig','svd'):
                self.axes[mode+'_'+method]=directions(mat,method)
    def pair(self,kind,center,scale):
        mean=self.means[center][self.gender]
        if kind=='shift':
            return (mean+self.radius*scale*self.resid,)*2
        if kind=='unchanged':return (self.w[self.rows],)*2
        if kind=='copyrows':return (self.w[t.cat([r[:self.k//2] for r in self.ranked])],)*2
        vect=self.axes[kind.replace('_cross','')]
        a,b=[self.simplex@v[:,:self.k-1].T for v in vect]
        if kind.endswith('_cross'):b=b.roll(1,dims=0)
        return mean+self.radius*scale*a,mean+self.radius*scale*b

def weights(codes,kind,center,scale,ablate='none'):
    wi=codes.w.float().clone()
    wo=codes.w.float().clone()
    a,b=codes.pair(kind,center,scale)
    if ablate!='in':wi[codes.rows]=a.float()
    if ablate!='out':wo[codes.rows]=b.float()
    return wi,wo
@t.inference_mode()
def modified_hidden(c,wi,x):
    h=t.cat([c.m.prefix.expand(len(x),-1,-1),F.embedding(x,wi)],1)
    for _ in range(4):h=c.m.advance(h)
    return c.m.last(h[:,1:])

@t.inference_mode()
def code_eval(c,wi,wo,d,alias=True):
    rows=[]
    for _,b in slices(tensorize(d),12):
        x=b['alias' if alias else 'x']
        y=b['alt' if alias else 'label']
        q=b['len']-1
        z=F.linear(takeh(modified_hidden(c,wi,x),q),wo)
        lp=z.log_softmax(-1)
        tab=target_table(lp,b,x,y)
        tab['p_answer']=takeh(lp,y).exp()
        tab['p_cands']=tab['p_answer']+takeh(lp,tab['other']).exp()
        rows.append(tab)
    return join(rows)
def describe(c,tables,folder,tag):
    results={}
    for name,r in tables.items():
        np.savez_compressed(folder/f'{tag}-{name}.npz',**r)
        stats=summary(r)
        if 'p_cands' in r:stats['p_cands']=float(r['p_cands'].mean())
        results[name]=stats
    write_json(folder/f'summary-{tag}.json',results)

def screen():
    folder=Path('dict-dev')
    folder.mkdir(exist_ok=True)
    c=Core(21713)
    if not (folder/'responses.npz').exists():responses(c,folder)
    codes=Codes(c,load_responses(folder),'dev')
    d=load('dev',96)
    tables={}
    kinds=('shift','pca','random','source_eig','source_svd','diff_eig','diff_svd','sum_eig','sum_svd')
    settings=[('unchanged','mean',1.),('copyrows','top',1.)]+[(k,'top',s) for s in (1.,1.5) for k in kinds]
    for k,center,s in settings:
        name=f'{k}-{center}-{s}'
        wi,wo=weights(codes,k,center,s)
        tab=code_eval(c,wi,wo,d)
        tables[name]=tab
        stats=summary(tab)
        print(name,*[round(stats[key],5) for key in ['correct','pair','nll','lexical_mass']],flush=True)
    describe(c,tables,folder,'dev96')
if __name__=='__main__':screen()
