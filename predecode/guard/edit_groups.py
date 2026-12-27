"""Sensitivity to exact repeated programs across different task IDs."""
from guard.edit_results import join,write,compare,np
from guard.edit_inputs import rows,group,sha,dev
from collections import defaultdict
def main():
    report=[]
    for name in ('cie','hef'):
        by_hash=defaultdict(set)
        for _,q in rows(name):
            h=sha(q['source'].encode());g=group(q['metadata'])
            by_hash[h].add(g)
        dup=[sorted(v) for v in by_hash.values() if len(v)>1]
        print(name,'raw sources',len(by_hash),'shared groups',dup)
        ids={g for row in by_hash.values() for g in row}
        train=dev(name,ids)
        parent={g:g for g in ids}
        def component(g):
            while g!=parent[g]:g=parent[g]
            return g
        for line in dup:
            for a in line[1:]:parent[component(a)]=component(line[0])
        assert not {component(k) for k in train}&{component(j) for j in ids-train}
        meta,z,keys=join(name,'held')
        groups=np.array([component(int(r['group'])) for r in meta])
        labels,ix=np.unique(groups,return_inverse=True)
        m=len(labels)
        boot=np.random.default_rng(358383).multinomial(m,[1/m]*m,size=10000).astype(float)
        for method in ('paid_learn2','free_learn2'):
            for ref in ('first','last','free_backoff','paid_backoff','strict'):
                row=compare(z,keys,ix,method,ref,16,boot)
                report.append(dict(dataset=name,**row))
                if method=='paid_learn2':print(ref,m,*(round(row[k],3) for k in ('saving','lo','hi')),flush=True)
    write('cr-source-components',report)
if __name__=='__main__':main()
