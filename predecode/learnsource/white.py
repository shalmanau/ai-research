"""Measure name-transfer directions under an empirical background-logit constraint."""
from static_eval import *

@t.inference_mode()
def calibrating_states(c,n=128):
    d=tensorize(load('train',n))
    z=[]
    for _,b in slices(d,12):
        h=c.base(b['x'])
        q=b['len']-1
        extra=((t.arange(8,dtype=t.float32)[None]+.5)*q[:,None]/8).long()
        idx=t.cat([q[:,None],extra],1)
        z.append(c.m.last(takeh(h,idx)).double())
    return t.cat(z)
def regularized(h,penalty=.1):
    m0=h[:,0]
    m1=h[:,1:].flatten(0,1)
    C=.5*(m0.T@m0/len(m0)+m1.T@m1/len(m1))
    C+=penalty*C.diag().mean()*t.eye(C.shape[0])
    val,U=t.linalg.eigh(C)
    whitener=(U*val.rsqrt())@U.T
    assert (whitener@C@whitener-t.eye(192)).abs().max()<1e-8
    return C,whitener
@dataclass(frozen=True)
class WhiteEdit:
    method:str
    radius:float=1.5
    scale:float=1.
    ridge:float=.1
    def key(self):
        return f'{self.method}-r{self.radius:g}-s{self.scale:g}-p{self.ridge:g}'
class Factory:
    def __init__(self,c,maps,pool):
        self.c=c
        self.maps=maps
        self.codes=Codes(c,maps,pool)
        h=calibrating_states(c)
        d=load('train',128)
        self.h=h
        self.y=t.tensor(d['label'],dtype=t.long)
        self.z=F.linear(h,self.codes.w)
        self.plain=self.z[:,0].argmax(1)==self.y
        held=self.codes.rows
        assert not t.isin(self.y,held).any()
        self.normal=self.z.logsumexp(-1)
        self.reserved=self.z[:,:,held].logsumexp(-1)
        self.best=self.z[:,0].max(1).values
        self.axes={}
    def basis(self,method,penalty):
        key=(method,penalty)
        if key in self.axes:return self.axes[key]
        C,H=regularized(self.h,penalty)
        src,other,shuffle=self.maps
        maps={'src':src,'all':src+other,'diff':src-other,'wrong':other,'shuffle':shuffle}
        k=self.codes.k-1
        if method in maps:
            v,w=directions(H@maps[method],'svd')
            x=v[:,:k]
            y=H@w[:,:k]
            assert ((y.T@C@y)-t.eye(k)).abs().max()<1e-7
        else:
            x,y=[m[:,:k] for m in self.codes.axes[method]]
            y=y/t.sqrt((y*(C@y)).sum(0,keepdim=True))
        inp=self.codes.simplex@x.T
        out=self.codes.simplex@y.T
        # Controls receive the same row-wise RMS normalization under C.
        out=out/t.sqrt((out*(out@C)).sum(1,keepdim=True))
        self.axes[key]=(inp,out)
        return inp,out
    def fit(self,a):
        codes=self.codes
        vi,vo=self.basis(a.method,a.ridge)
        mean=codes.means['mean'][codes.gender]
        top=codes.means['top'][codes.gender]
        wi=top+a.radius*codes.radius*vi
        wo=mean+a.scale*vo
        za=F.linear(self.h,wo)
        zd=F.linear(self.h,top-mean)
        valid=[]
        for tick in range(-50,21):
            alpha=tick/20
            z=za+alpha*zd
            # The input rows are absent from all clean calibration contexts, so the cost
            # follows exactly by replacing only these terms in the softmax denominator.
            penalty=t.log1p((z.logsumexp(-1)-self.normal).exp()-(self.reserved-self.normal).exp())
            lost=int((self.plain&(z[:,0].max(1).values>=self.best)).sum())
            main=float(penalty[:,0].mean())
            others=float(penalty[:,1:].mean())
            if lost<=1 and main<=.10 and others<=.02:
                valid.append(dict(alpha=alpha,lost=lost,main=main,others=others))
        if not valid:return None,dict(feasible=False)
        stats=valid[-1]
        ri=codes.w.float().clone()
        ro=ri.clone()
        ri[codes.rows]=wi.float()
        ro[codes.rows]=(wo+stats['alpha']*(top-mean)).float()
        return (ri,ro),dict(feasible=True,**stats)
def screen_white():
    folder=Path('dict-dev')
    c=Core(21713)
    f=Factory(c,load_responses(folder),'dev')
    d=take(load('dev'),slice(224,None))
    print('white dev',len(d['x']),flush=True)
    stats={}
    for meth in ('src','all','diff','wrong','shuffle','pca','random','source_svd','source_eig'):
        variants={}
        for radius in (1.,1.5):
            for scale in (.5,1.,1.5):
                a=WhiteEdit(meth,radius,scale)
                pair,info=f.fit(a)
                stats[a.key()]=info
                if pair:variants[a.key()]=pair
        if variants:static_all(c,variants,d,folder,'white-'+meth,alias=True)
    write_json(folder/'white-calibration.json',stats)
if __name__=='__main__':screen_white()
