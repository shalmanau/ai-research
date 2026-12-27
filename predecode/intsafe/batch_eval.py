"""Independent audit of client-to-client assignment, masks of change and CPU time."""
import json,gzip,sys
from pathlib import Path
from intsafe.consistency_eval import dump
from intsafe.edit_eval import compare,ratios
def audit(path,factor=False):
    data=json.load(gzip.open(path));r=data['runs'];n=data['n'];B=data['group'];G=len(r)
    assert data['complete'] and n==B*G and G>=B==8
    L=data['limit'];tag=data['tag']
    if factor:
        assert (tag,n,L,data['start'])==('smol',64,16,832)
        assert len(set(data['graphs'].values()))==4
        assert data['graphs']['fixed']==data['aligned']
    else:assert (tag,n,L,data['start']) in (('smol',128,16,640),('qwen',64,8,768))
    modes=['serial','base','base2','fixed','fixed2']+(['head','head2','local','local2'] if factor else [])
    assert all(row['index']==i and sorted(row['plan'])==sorted(row['arms'])==sorted(modes) for i,row in enumerate(r))
    def entry(i,k):return r[i]['arms'][k]
    ids=[u['document'] for i in range(G) for u in entry(i,'serial')['docs']]
    assert len(set(ids))==n
    data_by_arm={};results=[];detail=[]
    for k in modes:
        slots={};docs={}
        for i in range(G):
            e=entry(i,k)
            if k=='serial':
                assert len(e['individual'])==B and all(len(a)==L for a in e['individual'])
                assert [sum(t) for t in zip(*e['individual'])]==e['times']
            assert len(e['times'])==L and min(e['times'])>0 and len(e['docs'])==B
            for b,d in enumerate(e['docs']):
                doc=d['document']
                idx=((i+b)%G if k.endswith('2') else i)*B+b
                assert doc==ids[idx] and doc not in docs and idx%B==b
                assert len(d['words'])==len(d['logits'])==len(d['kv'])==L
                assert all(len(h)==64 for h in d['logits']+d['kv']+[d['visible'],d['natural'],d['ids_digest']])
                slots[doc]=set(q['document'] for q in e['docs'])-{doc}
                assert len(slots[doc])==7
                docs[doc]=d
        data_by_arm[k]=[docs[i] for i in ids]
        assert [d['ids_digest'] for d in data_by_arm[k]]==[d['ids_digest'] for d in data_by_arm['serial']]
        if k=='serial':
            original=slots
            assert len({d['ids_digest'] for d in docs.values()})==n
        elif k.endswith('2'):assert all(not slots[i].intersection(original[i]) for i in ids)
        else:assert original==slots
    contrast=[(m,'serial') for m in modes]+[(k,k[:-1]) for k in modes if k.endswith('2')]
    if factor:contrast += [('head','base'),('local','fixed'),('head2','base2'),('local2','fixed2')]
    for k,ref in contrast:
        u=data_by_arm[k];v=data_by_arm[ref]
        rec=dict(tag=tag,n=n,arm=k,ref=ref,length=L,**compare(u,v),early=sum(q['stop']<L for q in u))
        for idx,(x,y) in enumerate(zip(u,v)):
            detail.append(dict(tag=tag,document=ids[idx],slot=idx%B,arm=k,ref=ref,
                first_diff=next((i+1 for i,(a,b) in enumerate(zip(x['words'],y['words'])) if a!=b),0),
                visible=int(x['visible']!=y['visible']),natural=int(x['natural']!=y['natural']),
                logits=sum(a!=b for a,b in zip(x['logits'],y['logits'])),
                kv=sum(a!=b for a,b in zip(x['kv'],y['kv']))))
        for key,s in [('all',slice(None)),('fill',slice(0,1)),('decode',slice(1,None))]:
            t,c=[[sum(entry(i,z)['times'][s]) for i in range(G)] for z in (ref,k)]
            rec[key]=sum(c);rec[key+'_ratio']=sum(t)/sum(c)
            if not k.endswith('2'):
                _,lo,hi=ratios(t,c)
                rec[key+'_lo']=lo;rec[key+'_hi']=hi
        results.append(rec)
        print(tag,k,'vs',ref,'visible, words, logit, KV, first KV',*[rec[f] for f in ('visible','words','logits','kv','kv_first')],
          'times, ratios',*[round(rec.get(f,-1),4) for f in ('all','all_ratio','all_lo','all_hi','decode_ratio')])
    return results,detail
def main(files):
    out=[];detail=[]
    for path in sorted(files):
        rows,d=audit(path)
        out+=rows;detail+=d
    dump('results/dl-summary.csv',out)
    dump('results/dl-documents.csv',detail)
if __name__=='__main__':main(sys.argv[1:] or [x for x in Path('data/dllocal').glob('dl-*.json.gz') if 'dev' not in x.name])
