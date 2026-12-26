"""Remove collection-order correlations by pooling, then re-randomizing each side."""
from common import *

def balance():
    parts=['train','dev','test']
    d=[load(k) for k in parts]
    n=sum(len(v['x']) for v in d)
    data={k:np.concatenate([a[k] for a in d]) for k in d[0]}
    g=np.random.default_rng(814533)
    p=np.stack([g.permutation(np.arange(side,n,2)) for side in range(2)],1).flatten()
    meta=json.loads(Path('corpus.json').read_text())
    assert 'shuffle_seed' not in meta
    meta['shuffle_seed']=814533
    fname=Path('cases.tsv')
    lines=fname.read_text().splitlines()
    assert all(r.split('\t',1)[0] in parts for r in lines[1:n+1])
    out=[lines[0]]
    first=0
    for part,old in zip(parts,d):
        idx=p[first:first+len(old['x'])]
        first+=len(old['x'])
        a=take(data,idx)
        a['alias'][:]=a['x']
        a['alt'][:]=a['label']
        for j,i in enumerate(idx):
            assert (a['src'][j]>a['dst'][j])==(j%2)
            if part!='train':
                alt,table=renaming(a['x'][j],np.flatnonzero(a['mask'][j]),part,int(a['doc'][j])+110000)
                a['alias'][j]=alt
                a['alt'][j]=table[int(a['label'][j])]
            out.append(part+'\t'+lines[i+1].split('\t',1)[1])
        np.savez_compressed(CACHE/(part+'.npz'),**a)
        meta['splits'][part].update(sha=sha(CACHE/(part+'.npz')),minlen=int(a['len'].min()),
            avglen=float(a['len'].mean()),mean_gap=float(np.mean(a['len']-a['src'])))
    out.extend(lines[n+1:])
    fname.write_text('\n'.join(out)+'\n')
    meta['cases_sha']=sha(fname)
    write_json('corpus.json',meta)
    print('balanced',meta['cases_sha'])
if __name__=='__main__':balance()
