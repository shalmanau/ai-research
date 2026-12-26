"""Frozen four-layer convolutional reader. Fold f only reads ideal subjects outside group f."""
from windows import *
import math,torch as t,torch.nn as nn,torch.nn.functional as F
t.set_num_threads(int(os.environ.get('THREADS','1')))
out=Path('reports/field')
def train_data(fold):
    pairs=[windows(i,'ideal')[:2] for i in source_ids(fold)]
    X,Y=[np.concatenate(z) for z in zip(*pairs)]
    return X,Y
def so3(z):
    u,s,v=np.linalg.svd(z)
    u[:,:,-1]*=np.linalg.det(u@v)[:,None]
    return u@v
def raw(x):
    return x.reshape(len(x),x.shape[1],-1)
def inv(x):
    a=x[...,0,:];g=x[...,1,:]
    d=lambda u,v:(u*v).sum(-1)
    n=lambda u:np.sqrt(d(u,u))
    v=[n(a),n(g),d(a,g)]
    for l in (1,5,12,25):
        a1=np.roll(a,l,axis=1);g1=np.roll(g,l,axis=1)
        v.extend((d(a,a1),d(g,g1),d(a,g1),d(g,a1)))
    return raw(np.stack(v,axis=-1)).astype('f')
def design(name):
    return inv if name=='invariant' else raw
class Conv(nn.Module):
    def __init__(self,width):
        super().__init__()
        layers=[]
        for c,k in [(64,7),(88,5),(112,5),(144,3)]:
            layers.extend([nn.Conv1d(width,c,k,2,k//2,bias=False),nn.BatchNorm1d(c),nn.GELU()])
            width=c
        self.seq=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Dropout(.25),nn.Linear(width*2,33))
    def forward(self,x):
        z=self.seq(x)
        return self.head(t.cat([z.mean(-1),z.amax(-1)],-1))
def ckpt(fold,seed,name):
    return out/f'field-{name}-{fold}-{seed}.pt'
def fit(fold,seed=3107,name='base',epochs=28):
    out.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic();rng=np.random.default_rng(seed)
    t.manual_seed(seed)
    X,Y=train_data(fold)
    f=design(name)
    x=f(X);D=x.shape[-1]
    m=x.mean((0,1),dtype='d').astype('f');s=x.std((0,1),dtype='d').astype('f').clip(min=1e-5)
    Y=t.tensor(Y,dtype=t.long)
    T=t.from_numpy(((x-m)/s).transpose(0,2,1).copy())
    del x
    model=Conv(D)
    opt=t.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    log=[]
    print('training',fold,seed,name,T.shape,source_ids(fold),flush=True)
    for it in range(epochs):
        for gr in opt.param_groups:gr['lr']=.002*(.05+.95*math.cos(it*math.pi/(2*epochs))**2)
        good=0;tot=0
        for sl in t.randperm(len(Y)).split(128):
            if name=='aug':
                R=so3(rng.normal(size=(len(sl)*9,3,3))).reshape(len(sl),1,9,3,3).astype('f')
                u=t.from_numpy(((f(X[sl.numpy()]@R)-m)/s).transpose(0,2,1).copy())
            else:u=T[sl]
            opt.zero_grad(set_to_none=True)
            z=model(u)
            loss=F.cross_entropy(z,Y[sl],label_smoothing=.04)
            loss.backward();opt.step()
            good+=int((z.argmax(1)==Y[sl]).sum())
            tot+=float(loss.detach())*len(sl)
        row=dict(fold=fold,seed=seed,kind=name,epoch=it+1,rows=len(Y),correct=good,loss=tot/len(Y))
        log.append(row)
        print(fold,name,it+1,round(good/len(Y),4),round(tot/len(Y),4),round(time.monotonic()-t0,1),flush=True)
    model.eval()
    table(f'field_train_{name}_{fold}_{seed}',log)
    t.save(dict(fold=fold,seed=seed,channels=D,sensors=tuple(source_ids(fold)),kind=name,mean=t.from_numpy(m),std=t.from_numpy(s),state=model.state_dict()),ckpt(fold,seed,name))
def predictor(fold,seed=3107,name='base',load=None):
    a=t.load(load or ckpt(fold,seed,name),weights_only=True,map_location='cpu')
    assert set(a['sensors'])==set(source_ids(fold))
    model=Conv(a['channels']);model.load_state_dict(a['state']);model.eval()
    m,s=a['mean'].numpy(),a['std'].numpy()
    init={k:v.clone() for k,v in model.state_dict().items()}
    def tensor(x):return t.from_numpy(((design(name)(x)-m)/s).transpose(0,2,1).copy())
    @t.inference_mode()
    def pred(z,adapt=None):
        if adapt is not None:
            model.load_state_dict(init)
            for mod in model.modules():
                if isinstance(mod,nn.BatchNorm1d):
                    mod.train();mod.momentum=1.
            model(tensor(adapt))
            model.eval()
        y=t.cat([model(x) for x in tensor(z).split(256)])
        if adapt is not None:model.load_state_dict(init)
        return y.numpy()
    return pred
if __name__=='__main__':
    for name in sys.argv[2].split(','):
        for seed in map(int,sys.argv[3].split(',')):
            for fold in map(int,sys.argv[1].split(',')):fit(fold,seed,name)
