"""Exploratory extension: frequency vs number of unique samples."""
from experiment import *

def train(seed,k,n,unique,data,extended=False):
    x,y,xt,yt=data
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    pool=[rng.choice(np.flatnonzero(y==i),100,replace=False) for i in range(10)]
    target=np.resize(pool[k][:unique],n)
    others=[i for i in range(10) if i!=k]
    order=rng.permutation(others)
    ids=[pool[i][:((906-n)//9+(j<(906-n)%9))] for j,i in enumerate(order)]
    ids=torch.tensor(np.concatenate([target]+ids))
    assert len(ids)==906
    net=nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Linear(32,10))
    opt=torch.optim.Adam(net.parameters(),lr=.01)
    for _ in range(9):
        for j in ids[torch.randperm(len(ids))].split(96):
            opt.zero_grad()
            nn.functional.cross_entropy(net(x[j]),y[j]).backward()
            opt.step()
    selected=yt==k
    rec=(net(xt[selected]).argmax(1).numpy()==k).mean()
    params=[p.detach().numpy().astype(float) for p in net.parameters()]
    a=inspect(params)
    if extended:
        w,b,v,c=params
        a=np.c_[a,(v-v.mean(0))@w]
    return a,rec

def run():
    x,y=load_digits(return_X_y=True)
    x,xt,y,yt=train_test_split(x/16,y,test_size=.30,random_state=33,stratify=y)
    data=torch.FloatTensor(x),torch.LongTensor(y),torch.FloatTensor(xt),yt
    df=pd.read_csv('features.csv.gz')
    tr=df[df.group=='train']
    models=[]
    for rnd in [7,11,13]:
        model=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(24,12),activation='tanh',
            max_iter=500,random_state=rnd))
        model.fit(tr.filter(regex='^inv_').values,tr.target)
        models.append(model)
    rows=[]
    for i in range(100):
        k=i%10
        for n,u in [(6,6),(30,6),(90,6),(30,30),(90,30),(90,90)]:
            f,r=train(5000+i,k,n,u,data)
            scores=np.mean([m.predict_proba(f)[:,1] for m in models],axis=0)
            rows.append(dict(seed=5000+i,digit=k,exposures=n,unique=u,
                             identified=int(scores.argmax()==k),score=scores[k],recall=r))
    d=pd.DataFrame(rows)
    d.to_csv('followup.csv',index=False)
    return d

def summarize(d):
    s=d.groupby(['unique','exposures'])[['identified','recall','score']].mean()
    print(s.round(4))
    fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained')
    s.index=[f'{u} / {n}' for u,n in s.index]
    s=s.rename(columns=dict(identified='Угадан класс',recall='Полнота класса'))
    s.iloc[:,:2].plot.bar(ax=ax,rot=0,color=['#1b7a76','#c55e38'])
    ax.axhline(.1,ls=':',color='k')
    ax.set(xlabel='Разных примеров / показов за эпоху',ylabel='Доля',ylim=(0,1.08))
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.0),ncol=2)
    fig.savefig('dose.png',dpi=180)
    plt.close(fig)
    for m in ['identified','recall','score']:
        z=d.pivot(index='seed',columns=['unique','exposures'],values=m)
        for a,b in [((6,6),(6,90)),((6,90),(90,90)),((6,30),(30,30))]:
            x=(z[a]-z[b]).values
            print(m,a,b,round(x.mean(),4),np.quantile(np.random.default_rng(42).choice(x,(10000,len(x))).mean(1),[.025,.975]))
if __name__=='__main__':
    summarize(run())
