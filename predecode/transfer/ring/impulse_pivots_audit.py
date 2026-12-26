"""Recompute the pivot choices by orthogonal least squares, then audit held-out windows."""
from impulse_audit import *
DEST=ROOT/'pivots'
def round_bf16(val):
    u=int(np.float32(val).view(np.uint32))
    return float(np.uint32((u+32767+((u>>16)&1))&0xffff0000).view(np.float32))

def geometry():
    stats=[];records=[];best=[]
    locked=json.loads((DEST/'frozen.json').read_text())
    for tag in MODELS:
        dst=DEST/tag
        assert locked[tag]==sha(dst/'choice.json')
        info=json.loads((dst/'choice.json').read_text())
        for file,value in info['raw'].items():assert sha(dst/file)==value
        validation=json.loads((dst/'held.json').read_text())
        assert validation['sha']==sha(dst/'held.npy')
        vmax=128000 if tag=='muon' else 50256
        for seq,seed,n in [(info['ids'],711043,6),(validation['ids'],712616,24)]:
            assert seq==np.random.default_rng(seed).choice(vmax,n,replace=False).tolist()
        assert not set(info['ids'])&set(validation['ids'])
        G=np.load(dst/'profiles.npy')
        m=min(4,info['k']-info['a'])
        assert G.shape==(info['k']-info['a'],1536 if tag=='muon' else 896)
        top=list(np.argsort(-np.linalg.norm(G,axis=0),kind='stable')[:m])
        ix=[];res=G.copy()
        for v in info['qr_lengths']:
            c=np.linalg.norm(res,axis=0).argmax()
            assert np.isclose(np.linalg.norm(res[:,c]),v)
            ix.append(int(c))
            subset=G[:,ix]
            res=G-subset@np.linalg.lstsq(subset,G,rcond=None)[0]
        assert info['columns']=={'qr':ix,'top':top}
        volume_ref=np.prod(info['qr_lengths'])
        for key,z in [('qr',ix),('top',top)]:
            block=G[:,z]
            projected=block@np.linalg.lstsq(block,G,rcond=None)[0]
            ratio=1.-((G-projected)**2).sum()/(G**2).sum()
            singular=np.linalg.svd(block,compute_uv=False)
            volume=np.prod(singular)
            stats.append(dict(model=tag,rule=key,columns=' '.join(map(str,z)),rank=np.linalg.matrix_rank(block),
                              power=ratio,volume=volume,vol_rel=volume/volume_ref,
                              cond=singular[0]/singular[-1],shared=len(set(top)&set(ix))))
        x=np.load(dst/'fit.npy');held=np.load(dst/'held.npy')
        rows=read(dst/'trials.csv')
        for data,n in ((x,6),(held,24)):
            assert data.shape==(len(rows),n,2) and np.isfinite(data).all()
        for i,row in enumerate(rows):
            assert int(row['index'])==i
            for key,allowed in (('qr',ix),('top',top)):
                assert int(row[key])==int(int(row['col']) in allowed)
            off=int(row['offset'])
            assert 0<=off<m
            beta=(info['L']-info['k'])/(info['k']-info['a']-off)
            drive=beta*float(row['speed'])/float(row['gain'])*float(row['direction'])
            assert beta==float(row['beta']) and np.isclose(drive,float(row['drive']))
            assert round_bf16(drive+float(row['before']))==float(row['after'])
            for j,name in enumerate(('O','V')):assert np.isclose(float(row[name]),x[i,:,j].mean())
            records.append(dict(model=tag,**row,heldO=held[i,:,0].mean(),heldV=held[i,:,1].mean()))
        for rule in ('qr','top'):
            pool=np.array([i for i,r in enumerate(rows) if int(r[rule])])
            assert len(pool)<=m*m
            for j,name in enumerate(('O','V')):
                key=rule+'_'+name
                i=pool[x[pool,:,j].mean(axis=1).argmin()]
                assert i==info['index'][key]
                e=info['edits'][key]
                assert all(float(rows[i][col])==num for col,num in e.items())
                best.append(dict(model=tag,method=key,probes=len(pool),unique_total=len(rows),index=i,**e,
                                 fitO=x[i,:,0].mean(),fitV=x[i,:,1].mean(),heldO=held[i,:,0].mean(),
                                 heldV=held[i,:,1].mean(),ratio_to_held_opt=held[i,:,j].mean()/held[pool,:,j].mean(1).min()))
    write(stats,DEST/'geometry.csv');write(records,DEST/'trials.csv');write(best,DEST/'selection.csv')

def articles():
    excluded={z['article'] for k in MODELS for z in json.loads((ROOT/k/'eval.json').read_text())['source']['articles']}
    excluded|={z['article'] for z in json.loads((ROOT/'equiv/articles.json').read_text())['articles']}
    excluded|={z['article'] for k in MODELS for z in json.loads((ROOT/'delay'/(k+'-windows.json')).read_text())['articles']}
    stats=[];effects=[]
    for tag in MODELS:
        dst=DEST/tag
        info=json.loads((dst/'choice.json').read_text())
        cfg=json.loads((dst/'windows.json').read_text())
        test={item['article'] for item in cfg['articles']}
        assert len(test)==16 and min(test)>=100 and not test&excluded
        for name,val in info['edits'].items():assert cfg['cases'][name]==val
        assert cfg['cases']['q']==json.loads((ROOT/tag/'once.json').read_text())['choice']
        with np.load(dst/'text.npz') as data:
            methods=data['methods'].tolist();z=data['scores'].astype(float)
        assert methods==['teacher','ordinary','advance']+list(cfg['cases'])
        assert z.shape==(len(methods),16,43,4) and np.isfinite(z).all() and (z[0,:,:,0]==0.).all()
        assert np.isin(z[:,:,:,2:],(0,1)).all()
        for a,x in cfg['cases'].items():
            for b,y in cfg['cases'].items():
                if x==y:assert np.array_equal(z[methods.index(a)],z[methods.index(b)])
        groups={name:y.mean(1)*S for name,y in zip(methods,z)}
        den=groups['ordinary'][:,0]
        w=np.random.default_rng(814329).multinomial(16,np.full(16,1/16),size=20000)/16
        for name,y in groups.items():
            fraction=1-y[:,0].mean()/den.mean()
            ci=stat(1-(w@y[:,0])/(w@den))
            stats.append(dict(model=tag,method=name,**dict(zip(FIELDS,y.mean(0))),fraction=fraction,**ci))
            print(tag,name,'kl,nll,acc,agree',np.round(y.mean(0),5),'KL %',round(fraction*100,2))
        tests=[('qr_O',b) for b in methods if b not in ('teacher','qr_O')]
        tests+=[('qr_V','top_V'),('top_O','top_V')]
        for left,right in tests:
            delta=(groups[left]-groups[right])*GAIN
            for i,key in enumerate(FIELDS):
                g=delta[:,i]
                effects.append(dict(model=tag,left=left,right=right,metric=key,gain=g.mean(),**stat(w@g),
                                    wins=(g>0).sum(),p_sign=sign_p(g)))
    write(stats,DEST/'scores.csv');write(effects,DEST/'effects.csv')
if __name__=='__main__':
    geometry()
    if '--singles' not in sys.argv:articles()
