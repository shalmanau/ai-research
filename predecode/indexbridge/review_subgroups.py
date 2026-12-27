"""Exploratory sensitivity after observing the HEF effect in the <=5% subgroup."""
from pathlib import Path
import gzip,csv,json
import numpy as np


def group_contrast(q,g,ix):
    n=int(ix.sum())
    if not n:return dict(n=0)
    _,gid=np.unique(g[ix],return_inverse=True)
    count=int(gid.max()+1)
    first,second,third=q[ix].T
    x=np.bincount(gid,weights=first)
    y=np.bincount(gid,weights=second)
    z=np.bincount(gid,weights=third)
    boot=np.random.default_rng(358383).multinomial(count,[1/count]*count,size=10000).astype(float)
    def pair(a,b):
        draw=100*(1-(boot@a)/(boot@b))
        lo,hi=np.percentile(draw,[2.5,97.5])
        return dict(saving=100*(1-float(a.sum()/b.sum())),lo=float(lo),hi=float(hi),
                    paid_calls=int(a.sum()),base_calls=int(b.sum()),
                    wins=int((a<b).sum()),loss=int((a>b).sum()))
    return dict(n=n,groups=count,free=pair(x,y),protected=pair(x,z))


def one(name):
    with gzip.open('../results/cq-'+name+'-held.csv.gz','rt') as f:
        meta={int(r['id']):r for r in csv.DictReader(f)}
    tag={'learn2':('g16',),'backoff':('c16','g16')}
    tab={i:{} for i in meta}
    with gzip.open('../results/cr-'+name+'-held.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['method'] in tag:
                for k in tag[r['method']]:
                    tab[int(r['id'])][r['method']+k]=int(r[k])
    q=np.array([[r[k] for k in ('learn2g16','backoffc16','backoffg16')] for r in tab.values()])
    g=np.array([r['group'] for r in meta.values()])
    u,n,d=np.array([[int(r[k]) for k in ('dup','n','d')] for r in meta.values()]).T
    sets={'all':n>0,'low_edits':20*d<=n,'low_edits_nonzero':(20*d<=n)&(d>0),
          'high_edits':20*d>n,'exact_prefix':d==0}
    out={case:{label:group_contrast(q,g,subset&ix) for label,ix in
               [('all',n>0),('unique',u==0),('repeats',u!=0)]} for case,subset in sets.items()}
    for case in ('low_edits','low_edits_nonzero','high_edits'):
        print(name,case,[(k,v['n'],*[round(v['free'][j],3) for j in ('saving','lo','hi')])
                         for k,v in out[case].items() if v['n']],flush=True)
    return out


if __name__=='__main__':
    Path('review_subgroups.json').write_text(json.dumps({name:one(name) for name in ('cie','hef')},indent=2)+'\n')
