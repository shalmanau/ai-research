"""Exploratory paired cross-depth comparisons on the same 16 complete article windows."""
from impulse_audit import *
DEST=ROOT/'signed'
def run():
    full={};arr={}
    for k in (7,8,9):
        with np.load(DEST/f'muon/articles-{k}.npz') as data:
            methods=data['methods'].tolist();z=data['scores'].astype(float)
        assert np.isfinite(z).all() and z.shape==(len(methods),16,43,len(FIELDS))
        full[k]=z[methods.index('teacher')]
        for name,value in zip(methods,z):arr[(name,k)]=value
    assert np.array_equal(full[7],full[8]) and np.array_equal(full[7],full[9])
    arr['ordinary',10]=full[7]
    n=16
    w=np.random.default_rng(744109).multinomial(n,np.full(n,1/n),size=20000)/n
    table=[]
    for k in (7,8,9):
        left=arr['outward',k];right=arr['ordinary',k+1]
        delta=((left-right).mean(1)*S*GAIN)
        moved=(left[:,:,2]!=right[:,:,2])
        for i,key in enumerate(FIELDS):
            g=delta[:,i]
            q=np.quantile(w@g,[.025,.975,.025/9,1.-.025/9])
            table.append(dict(k=k,base_depth=k+1,metric=key,edited=left[:,:,i].mean()*S[i],original=right[:,:,i].mean()*S[i],
                              gain=g.mean(),lo=q[0],hi=q[1],lo9=q[2],hi9=q[3],wins=sum(g>0),p_sign=sign_p(g),
                              new_hits=int(left[:,:,2][moved].sum()),lost_hits=int(right[:,:,2][moved].sum())))
        print(k,'vs',k+1,delta.mean(0).round(5),'status flips',int(moved.sum()))
    write(table,DEST/'frontier.csv')
if __name__=='__main__':run()
