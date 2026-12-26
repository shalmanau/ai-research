from impulse_audit import *
def once():
    summary=[];out=[]
    for tag in MODELS:
        base=ROOT/tag
        manifest=json.loads((base/'once.json').read_text())
        rows=read(base/'once.csv')
        assert len(rows)==33 and sha(base/'once.csv')==manifest['sha']
        n=128000 if tag=='muon' else 50256
        assert np.array_equal(manifest['ids'],np.random.default_rng(711803).choice(n,32*6,replace=False).reshape(32,6))
        assert np.array_equal(manifest['base'],np.random.default_rng(711043).choice(n,6,replace=False))
        with np.load(base/'once-check.npz') as data:loss=data['loss'].astype(float);ids=data['ids']
        assert loss.shape==(33,24) and np.array_equal(ids,np.random.default_rng(711804).choice(n,24,replace=False))
        first=manifest['choice']
        probe=json.loads((base/'711043/choice.json').read_text())
        assert (first==probe['selected'])==manifest['matches']
        cols=read(base/'711043/addresses.csv')
        top=max(float(r['radial']) for r in cols)
        predicted=[q for q in cols if abs(float(q['radial'])-top)<1.e-6 and q['method'] in ('magnitude','both')]
        assert len(predicted)==1
        assert all(int(predicted[0][k])==first[k] for k in ('j','row','col'))
        for i,r in enumerate(rows):
            assert int(r['index'])==i-1
            assert np.sign(float(r['raw_delta']))==-np.sign(float(r['project']))
            assert np.isclose(float(r['delta']),float(r['after'])-float(r['before']))
        delta=np.abs([float(r['delta']) for r in rows[1:]])
        addr=lambda r:tuple(int(r[k]) for k in ('j','row','col'))
        matches=np.array([addr(r)==addr(first) for r in rows[1:]]).sum()
        assert matches==manifest['replication']
        cv=delta.std()/delta.mean()
        assert np.isclose(cv,manifest['cv'])
        v=loss[1:].mean(-1)
        summary.append(dict(model=tag,**first,delta=first['after']-first['before'],matches=int(manifest['matches']),
                            replication=matches,cv=cv,first_v=loss[0].mean(),median_v=np.median(v),best_v=v.min(),
                            worst_v=v.max(),improved=(v<1).sum(),clear=(v<=.9).sum(),calibration_sec=manifest['elapsed']))
        with np.load(base/'once-text.npz') as results:
            for split in ('noise','wiki'):
                x=results[split].astype(float)
                with np.load(base/f'{split}.npz') as raw:
                    names=raw['methods'].tolist();a=raw['scores'].astype(float)
                    ordinary=a[names.index('ordinary')];search=a[names.index('chosen')]
                if manifest['matches']:assert np.array_equal(search,x)
                q=x.mean(1)*S
                w=np.random.default_rng(54893).multinomial(len(q),np.full(len(q),1/len(q)),size=20000)/len(q)
                for name,other in [('ordinary',ordinary),('search',search)]:
                    a=other.mean(1)*S
                    for j,metric in enumerate(FIELDS):
                        g=(q[:,j]-a[:,j])*GAIN[j]
                        out.append(dict(model=tag,split=split,metric=metric,reference=name,score=q[:,j].mean(),
                                        base=a[:,j].mean(),gain=g.mean(),**stat(w@g),win=(g>0).sum()))
                    ratio=(w@(a[:,0]-q[:,0]))/(w@a[:,0])
                    out.append(dict(model=tag,split=split,metric='fraction_removed',reference=name,
                                    score=q[:,0].mean(),base=a[:,0].mean(),gain=1-q[:,0].mean()/a[:,0].mean(),
                                    **stat(ratio),win=(q[:,0]<a[:,0]).sum()))
        print(tag,summary[-1])
    write(summary,ROOT/'one_pass.csv');write(out,ROOT/'one_pass_effects.csv')

def identity():
    details=read(ROOT/'equiv/identity.csv')
    assert len(details)==64
    for z in details:
        assert all(float(z[k])<1.e-11 for k in ('tied','first','kernel','least_squares'))
        assert float(z['others'])>1.e-6

def small():
    path=ROOT/'small'
    choices=json.loads((path/'choices.json').read_text());obs=read(path/'results.csv')
    assert len(choices)==4 and len(obs)==24 and (path/'choices.sha256').read_text().strip()==sha(path/'choices.json')
    for row in choices:
        name=Path(row['src']).stem
        with np.load(path/f'{name}.npz') as raw:
            data=raw['data'];ve=raw['ve'];methods=raw['methods'].tolist()
        assert data.shape==(6,16,43,2)
        assert np.isin(data[...,1],(0,1)).all() and (data[0,...,0]==0.).all()
        for i,method in enumerate(methods):
            rec=next(r for r in obs if r['tag']==name and r['method']==method)
            assert np.isclose(float(rec['kl']),data[i,:,:,0].mean(dtype=float))
            assert np.isclose(float(rec['v_error']),ve.mean(dtype=float))
            assert np.isclose(float(rec['fraction']),1.-data[i,:,:,0].mean(dtype=float)/data[1,:,:,0].mean(dtype=float))
if __name__=='__main__':once();identity();small()

