"""Audit change of activation geometry and out-of-sample risk of a fixed scalar edit."""
from impulse_audit import *
DEST=ROOT/'tail'
E=ROOT/'equiv'
N=1024
def bf(z):
    u=np.asarray(z,dtype=np.float32).view(np.uint32)
    return ((u+32767+((u>>16)&1))&0xffff0000).view(np.float32).astype(float)
def field(rows,name):
    x=np.array([float(r[name]) for r in rows])
    assert np.isfinite(x).all()
    return x
def risk(x,f,threshold):
    y=x>threshold
    n=int(y.sum());m=len(x)-n
    if n*m:
        a=f[y][:,None];b=f[~y][None,:]
        auc=float(((a>b).sum()+.5*(a==b).sum())/(n*m))
    else:auc=''
    return dict(cases=n,auroc=auc,small=int(min(n,m)<5))

def main():
    cfg=json.loads((DEST/'config.json').read_text())
    for file,value in cfg['hashes'].items():assert sha(DEST/file)==value
    rows=read(DEST/'rows.csv');base=read(DEST/'steps.csv');moments=read(DEST/'moments.csv')
    assert len(base)==3*(N+1) and len(rows)==8*(N+1)
    excluded=set()
    for seed,n in ((711043,6),(711044,6),(711045,6),(711803,192),(711733,24),(711804,24),(712616,24)):
        excluded.update(np.random.default_rng(seed).choice(128000,n,replace=False))
    perm=np.random.default_rng(712734).permutation(128000)
    selected=perm[~np.isin(perm,list(excluded))][:N]
    def held(z):
        assert np.array_equal(field(z,'id'),np.r_[selected,112133])
        assert np.array_equal(field(z,'held'),np.r_[np.ones(N),0])
        return z[:-1]
    stats=[];docs=[];summary=[];checks=[]
    for tag in ('auto','weighted','pilot'):
        raw=[r for r in base if r['tag']==tag]
        z=held(raw)
        x=field(z,'loss')
        assert np.allclose(x,field(z,'signal')+field(z,'early'))
        v=dict(tag=tag,mean=x.mean(),median=np.median(x),p95=np.quantile(x,.95),p99=np.quantile(x,.99),
               worst=x.max(),maximum_id=selected[x.argmax()],bad112133=raw[-1]['loss'],
               early=field(z,'early').mean(),**risk(x,field(z,'guide'),1.))
        stats.append(v)
        print(tag,'original',v)
    for tag in ('auto','pilot'):
        info=json.loads((E/tag/'equivalence.json').read_text())
        e=cfg['acts'][tag];assert e==info['op']
        delta=e['after']-e['before']
        cols=read(E/tag/'columns.csv')
        q=[r for r in moments if r['anchor']==tag]
        assert np.array_equal(field(q,'col'),np.arange(1536))
        assert np.array_equal(field(cols,'column'),np.arange(1536))
        diag=field(q,'square');v=field(q,'cross');power=diag[e['col']]*delta**2
        old=field(cols,'original')
        frozen=field(cols,'after')-old
        recalc=bf(old+delta*v/diag)-old
        def error(d):return (d*d*diag-2*d*delta*v+power)/power
        def available(d):return (np.abs(d)<=info['cap'])&(d!=0)&~np.isin(np.arange(1536),[762,1240])
        allowed=field(cols,'eligible').astype(bool)
        assert np.array_equal(available(frozen),allowed)
        pool=(field(cols,'actual')<=.02)&allowed
        assert pool.sum()==info['passed']
        nom=error(frozen);refit=error(recalc)
        assert nom.min()>-1.e-10 and refit.min()>-1.e-10
        local=dict(anchor=tag,original=pool.sum(),frozen_kept=(pool&(nom<=.02)).sum(),
                   frozen_any=(allowed&(nom<=.02)).sum(),refit_any=(available(recalc)&(refit<=.02)).sum())
        print('geometry',local)
        values=[];den0=None;numerators=[]
        for i in range(4):
            item=cfg['aliases'][tag][str(i)]
            z=held([r for r in rows if r['anchor']==tag and r['index']==str(i)])
            c=item['col']
            assert (field(z,'col')==c).all() and pool[c]
            assert np.isclose(field(z,'local_num').sum()/field(z,'local_den').sum(),nom[c],rtol=1.e-10)
            num=field(z,'num');den=field(z,'den');x=num/den
            assert np.allclose(x,field(z,'ratio'))
            if den0 is None:den0=den
            assert np.array_equal(den,den0)
            numerators.append(num)
            vals=dict(anchor=tag,index=i,column=c,D=num.sum()/den.sum(),median=np.median(x),p95=np.quantile(x,.95),
                      p99=np.quantile(x,.99),worst=x.max(),worst_id=selected[x.argmax()],above1=(x>1).sum(),
                      concentration=np.sort(num)[-math.ceil(.01*N):].sum()/num.sum(),
                      local=nom[c],**risk(x,field(z,'rho'),.1))
            docs.append(vals);values.append(vals['D'])
            print(tag,c,'D',round(vals['D'],5),'worst',round(vals['worst'],3),'cases',vals['cases'],'AUROC',vals['auroc'])
        # Chunked bootstrap keeps peak memory independent of total resamples.
        rng=np.random.default_rng(71840);est=[]
        for start in range(0,20000,250):
            w=rng.multinomial(N,np.full(N,1/N),size=250)
            sample=(w@np.array(numerators).T)/(w@den0)[:,None]
            est.extend(np.median(sample,axis=1))
        lo,hi=np.quantile(est,[.025,.975])
        auc=[r['auroc'] for r in docs if r['anchor']==tag and r['auroc']!='']
        agg=dict(**local,D=np.median(values),lo=lo,hi=hi,nauc=len(auc),auc=np.median(auc) if auc else '')
        print('median',agg)
        summary.append(agg)
        checks.extend(dict(anchor=tag,col=c,origin=int(pool[c]),frozen=nom[c],refit=refit[c]) for c in range(len(nom)))
    write(stats,DEST/'anchors.csv');write(docs,DEST/'aliases.csv')
    write(summary,DEST/'summary.csv');write(checks,DEST/'local.csv')
if __name__=='__main__':main()
