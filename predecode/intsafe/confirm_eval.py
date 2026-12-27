"""DN. Independent wall and thread-time checks with paired resampling."""
import json,gzip,sys
from pathlib import Path
from intsafe.consistency_eval import dump
from intsafe.edit_eval import compare,ratios
def read(group):return json.load(gzip.open('data/'+group+'local/'+group+'-smol.json.gz'))
def run():
    data=read('dn');dm=read('dm');dl=read('dl')
    assert all(x['complete'] for x in (dl,dm,data))
    assert data['start']==896 and data['n']==64 and data['limit']==32
    for k in ('cpu','version','model','aligned','threads','transform'):assert data[k]==dl[k]==dm[k]
    assert all(data['graphs'][k]==dm['graphs'][k] for k in ('base','fixed','local'))
    def index(d):return [doc for a in d['runs'] for doc in a['arms']['serial']['docs']]
    for key in ('document','ids_digest'):
        rows=[x[key] for t in (dl,dm,data) for x in index(t)]
        assert len(set(rows))==len(rows)==256
    modes=['serial','base','local','local2','fixed']
    slots={};docs={};runs=data['runs'];assert len(runs)==8
    serial=index(data)
    for k in modes:
        dct={};batches={}
        for i,row in enumerate(runs):
            assert row['index']==i and sorted(row['plan'])==sorted(modes)==sorted(row['arms'])
            a=row['arms'][k]
            assert len(a['times'])==32 and min(a['times'])>0 and sum(a['times'])<=a['full']
            assert a['cpu']>0 and a['thread']>=a['cpu']
            if k=='serial':assert [sum(q) for q in zip(*a['individual'])]==a['times']
            assert len(a['docs'])==8
            ids={doc['document'] for doc in a['docs']}
            assert len(ids)==8
            for b,d in enumerate(a['docs']):
                ix=8*((i+b)%8 if k=='local2' else i)+b
                assert d['document']==serial[ix]['document'] and d['ids_digest']==serial[ix]['ids_digest']
                assert len(d['words'])==len(d['kv'])==len(d['logits'])==32
                assert all(len(h)==64 for h in d['kv']+d['logits']+[d['visible'],d['natural']])
                dct[ix]=d;batches[ix]=ids-{d['document']}
        docs[k]=[dct[i] for i in range(64)]
        slots[k]=batches
    assert all(not (slots['local2'][i]&slots['local'][i]) for i in range(64))
    summary=[];by=[]
    for k,ref in [(k,'serial') for k in modes]+[('local2','local'),('base','local'),('local','base'),('fixed','local')]:
        u,v=docs[k],docs[ref]
        rec=dict(arm=k,ref=ref,n=64,positions=64*32,**compare(u,v),early=sum(z['stop']<32 for z in u))
        for i,(x,y) in enumerate(zip(u,v)):
            by.append(dict(arm=k,ref=ref,document=x['document'],slot=i%8,
                visible=int(x['visible']!=y['visible']),natural=int(x['natural']!=y['natural']),
                words=int(x['words']!=y['words']),logits=sum(a!=b for a,b in zip(x['logits'],y['logits'])),
                kv=sum(a!=b for a,b in zip(x['kv'],y['kv']))))
        for field in ('all','decode','cpu','thread','full'):
            def get(e):
                if field=='all':return sum(e['times'])
                if field=='decode':return sum(e['times'][1:])
                return e[field]
            t,c=[[get(z['arms'][m]) for z in runs] for m in (ref,k)]
            rec[field]=sum(c);rec[field+'_ratio']=sum(t)/sum(c)
            if k!='local2':
                _,lo,hi=ratios(t,c)
                rec[field+'_lo']=lo;rec[field+'_hi']=hi
        summary.append(rec)
        print(k,'vs',ref,'visible, logit, KV',rec['visible'],rec['logits'],rec['kv'],'time, ratio, CI, CPU ratio, full ratio',
            *[round(rec.get(f,-1),4) for f in ('all','all_ratio','all_lo','all_hi','cpu_ratio','full_ratio')])
    dump('results/dn-summary.csv',summary);dump('results/dn-documents.csv',by)
if __name__=='__main__':run()
