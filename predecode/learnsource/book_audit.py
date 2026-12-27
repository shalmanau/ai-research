"""Align four left-to-right formats by original document, independent of BPE lengths."""
from audit import ROOT,read,SEEDS,dump,np

def align(mode):
    fixed,scores=read('cbt-'+mode)
    order=np.argsort(fixed['doc'])
    assert np.array_equal(fixed['doc'][order],np.arange(2500))
    return (fixed['book'][order],fixed['recoded'][order]==1,
            {k:v['correct'][:,order] for k,v in scores.items()})

def run():
    tables={mode:align(mode) for mode in ('original','rare','common','common_random')
            if all((ROOT/f'source-{s}'/f'cbt-{mode}.npz').exists() for s in SEEDS)}
    books,_,baseline=tables['original']
    assert all(np.array_equal(books,a[0]) for a in tables.values())
    rows=[]
    for mode,(_,changed,scores) in tables.items():
        if mode=='original':continue
        for ref,(_,other,old) in tables.items():
            if ref==mode:continue
            groups=dict(all=np.ones_like(changed),swapped=changed,untouched=~changed)
            if ref!='original':groups['joint']=changed&other
            for name in scores:
                for group,ok in groups.items():
                    a=scores[name][:,ok];b=old[name][:,ok]
                    per=(a-b).mean(0)
                    topic=books[ok]
                    gain=np.array([per[topic==n].mean() for n in np.unique(topic)])
                    rows.append(dict(mode=mode,ref=ref,name=name,group=group,n=int(ok.sum()),
                        accuracy=a.mean(),baseline=b.mean(),difference=per.mean(),
                        gained=(a*(1.-b)).mean(),lost=(b*(1.-a)).mean(),
                        titles=len(gain),wins=int((gain>0.).sum()),min_title=gain.min(),
                        min_drop_one=min(per[topic!=n].mean() for n in np.unique(topic)),
                        **dict(zip(map(str,SEEDS),(a-b).mean(1)))))
    if rows:dump(ROOT/'book-paired.csv',rows)
    print('CBT aligned',list(tables),'queries',len(books),'models',len(baseline),'pairs',len(rows))

if __name__=='__main__':run()
