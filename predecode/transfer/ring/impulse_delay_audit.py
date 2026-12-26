from impulse_audit import *
D=ROOT/'delay'
def main():
    stats=[];effects=[];timing=[]
    excluded={z['article'] for k in MODELS for z in json.loads((ROOT/k/'eval.json').read_text())['source']['articles']}
    excluded|={z['article'] for z in json.loads((ROOT/'equiv/articles.json').read_text())['articles']}
    records=json.loads((D/'choices.json').read_text())
    for tag in MODELS:
        path=D/(tag+'-choice.json')
        assert records[tag]==sha(path)
        info=json.loads(path.read_text())
        L,k,a,j=map(info.get,('L','k','a','j'))
        counts=np.array(info['counts']);weight=np.array(info['weight'])
        C=np.array([[t-a+int(s>j) for s in range(weight.shape[1])] for t in range(a,k)])
        assert np.array_equal(counts,C)
        x=(C*np.sqrt(weight)).ravel();y=(L-k)*np.sqrt(weight).ravel()
        beta=np.linalg.lstsq(x[:,None],y,rcond=None)[0][0]
        assert np.isclose(info['beta'],beta) and beta+1.e-10>=info['old']
        info2=json.loads((D/(tag+'-windows.json')).read_text())
        test={z['article'] for z in info2['articles']}
        assert len(test)==16 and min(test)>=100 and not test&excluded
        for method in ('q','Q'):
            plain=info['choices'][method];late=info['choices'][method+'_delay']
            assert all(plain[key]==late[key] for key in ('j','row','col','before'))
            timing.append(dict(model=tag,rule=method,L=L,k=k,old=info['old'],new=beta,
                               ratio=beta/info['old'],**plain,delayed=late['after']))
        with np.load(D/(tag+'.npz')) as file:
            names=file['methods'].tolist();z=file['scores'].astype(float)
        assert np.isfinite(z).all() and z.shape==(len(names),16,43,4) and (z[0,:,:,0]==0).all()
        w=np.random.default_rng(815274).multinomial(16,np.full(16,1/16),size=20000)/16
        groups={name:y.mean(1)*S for name,y in zip(names,z)}
        den=groups['ordinary'][:,0]
        for name,y in groups.items():
            fraction=1-y[:,0].mean()/den.mean()
            ci=stat(1-(w@y[:,0])/(w@den))
            stats.append(dict(model=tag,method=name,**dict(zip(FIELDS,y.mean(0))),fraction=fraction,**ci))
            print(tag,name,'kl,nll,acc,agree',np.round(y.mean(0),5),'fraction',round(fraction,3))
        for left,right in [('q_delay','q'),('Q_delay','Q'),('Q_delay','q_delay'),('Q','q'),
                           ('q_delay','advance'),('Q_delay','advance'),('q_delay','known'),('Q_delay','known')]:
            if right not in groups:continue
            delta=(groups[left]-groups[right])*GAIN
            for i,key in enumerate(FIELDS):
                g=delta[:,i]
                effects.append(dict(model=tag,left=left,right=right,metric=key,gain=g.mean(),**stat(w@g),
                                    wins=(g>0).sum(),p_sign=sign_p(g)))
    write(timing,D/'coefficients.csv')
    write(stats,D/'scores.csv')
    write(effects,D/'effects.csv')
if __name__=='__main__':main()

