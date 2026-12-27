"""Independent attribution summaries and checks against previously archived whole-graph endpoints."""
from intsafe.tables import labels,save,read,np,sha,pred,interval
def main(file='data/csisolate/cs-isolated.json.gz',cp='data/cpstate/cp-old.json.gz'):
    u=read(file);v=read(cp)
    src=v['metadata']
    assert u['complete'] and v['complete'] and src['input_sha']==u['sha']
    for kind in ('tokens','host','ids','version'):assert u[kind]==src[kind]
    t=u['sep'];n=len(u['ids'])-t
    assert t==36 and n==241 and len(u['outputs'])==23
    assert u['node']==v['runs']['expose_one']['selected']
    a={m:np.asarray(p,np.float32) for m,p in u['outputs'].items()}
    assert all(np.isfinite(x).all() and x.shape==(n,3) and sha(x.astype('<f4').tobytes())==u['hashes'][m] for m,x in a.items())
    print('host',u['host']['model'],'version',u['version'],'columns',u['shape'])
    for task,mode,skip in [('flag','exact',t),('expose_one','clipped',0)]:
        base=np.asarray(v['runs'][task]['logits'],np.float32)[skip:];d=a[mode]-base
        print('whole vs cut',task,mode,'classes',int((pred(base)!=pred(a[mode])).sum()),'logits',np.count_nonzero(d),
              'max abs',float(abs(d).max()))
    raw={k:sum(r[k] for r in u['tests']) for k in ('n','cells','rows','clipped','nonzero','vs_actual','vs_exact')}
    assert raw['n']==277
    print(raw)
    assert raw['vs_actual']==0 and raw['vs_exact']==raw['nonzero']
    sel=u['selection'];assert sel['ranked']==np.argsort(-np.asarray(sel['peak']),kind='stable').tolist()
    assert sel['column']==sel['ranked'][0]
    print('lead',sel['column'],'GELU',round(max(sel['peak']),4),'pair',sel['pair'],'peak',sel['largest'])
    test_labels=labels('rte')
    gold=np.asarray([test_labels[i] for i in u['ids'][t:]],int)
    table=[]
    for mode,x in a.items():
        w=pred(x);h=np.bincount(w,minlength=3)
        row=dict(mode=mode,n=n,contradiction=h[0],entailment=h[1],neutral=h[2],correct=int(((w==1)==gold).sum()))
        for b in (3,2):
            f=lambda c:pred(c) if b==3 else (pred(c)==1)
            p=f(x);q=f(a['exact']);r=f(a['clipped'])
            mask=q!=r
            keep=mask&(p==r)
            off=(~mask)&(p!=q)
            other=mask&(p!=r)&(p!=q)
            recover=mask&(p==q)
            assert np.array_equal(mask,keep|other|recover)
            vals=dict(disagree=int(mask.sum()),reproduce=int(keep.sum()),restore=int(recover.sum()),
                other=int(other.sum()),new=int(off.sum()),vs_exact=int((p!=q).sum()),vs_clipped=int((p!=r).sum()))
            row.update({name+str(b):v for name,v in vals.items()})
        print('%18s'%mode,list(h),'correct',row['correct'],'reproduce3',row['reproduce3'],'other3',row['other3'],'new3',row['new3'],
              'reproduce2',row['reproduce2'],'new2',row['new2'])
        table.append(row)
    save('cs-attribution',table)
    index={r['mode']:r for r in table}
    for size in (1,16):
        s='lead'+str(size)
        for k in ('3','2'):
            one=index[s];other=index['except_'+s];m=one['disagree'+k]
            print('size',size,'classes',k,'fraction recapitulated',one['reproduce'+k]/m,'fraction restored',other['restore'+k]/m)
if __name__=='__main__':main()
