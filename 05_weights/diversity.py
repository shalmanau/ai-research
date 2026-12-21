"""Fresh zoo, six distinct images repeated 15 times. Detect the class."""
from followup import *
from sklearn.covariance import LedoitWolf
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

def build():
    x,y=load_digits(return_X_y=True)
    x,xt,y,yt=train_test_split(x/16,y,test_size=.30,random_state=33,stratify=y)
    data=torch.FloatTensor(x),torch.LongTensor(y),torch.FloatTensor(xt),yt
    arr=[]
    for seed in range(6000,6420):
        k=seed%10
        a,rec=train(seed,k,90,6,data,extended=True)
        arr.append(a)
    np.savez_compressed('diversity.npz',features=np.array(arr))

def evaluate_diversity():
    x=np.load('diversity.npz')['features']
    y=np.eye(10)[np.arange(420)%10].astype(int)
    # distance from class-specific typical effective map, estimated out of fold
    def distances(train,test):
        out=[]
        for k in range(10):
            base=train[y[train,k]==0]
            cov=LedoitWolf().fit(x[base,k,24:])
            out.append(cov.mahalanobis(x[test,k,24:]))
        return np.stack(out,1)
    dist=np.zeros((420,10))
    for j in range(5):
        val=np.arange(j*60,j*60+60)
        dist[val]=distances(np.setdiff1d(np.arange(300),val),val)
    dist[300:]=distances(np.arange(300),np.arange(300,420))
    res=dict(seed=np.arange(6300,6420),target=y[300:].argmax(1),distance=dist[300:].argmax(1))
    for name,z in [('stats',x[:,:,:24]),('joint',np.dstack([x[:,:,:24],np.log1p(dist)]))]:
        for typ in ['linear','MLP']:
            ps=[]
            for rnd in ([7,11,13] if typ=='MLP' else [7]):
                head=(MLPClassifier(hidden_layer_sizes=(24,12),activation='tanh',max_iter=900,random_state=rnd)
                       if typ=='MLP' else LogisticRegression(max_iter=1000))
                m=make_pipeline(StandardScaler(),head)
                m.fit(z[:300].reshape(3000,-1),y[:300].ravel())
                ps.append(m.predict_proba(z[300:].reshape(1200,-1))[:,1].reshape(-1,10))
            res[name+'_'+typ]=np.mean(ps,axis=0).argmax(1)
    d=pd.DataFrame(res)
    d.to_csv('diversity.csv',index=False)
    print(d.iloc[:,2:].eq(d.target,axis=0).mean())
    return d

if __name__=='__main__':
    build()
    evaluate_diversity()
