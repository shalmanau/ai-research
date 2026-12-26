"""Frozen BW: fixed lengths, unrealisable ceiling, two label-free readout policies, precision check."""
from collections import Counter
import numpy as np
from thought.score import read,table,vector,flop,bill
from pathlib import Path
import sys
def grid(dense,short):
    long=read([dense]);pilot=read([short]);key=lambda r:(r['domain'],r['split'],r['id'])
    index={key(r):r for r in pilot}
    caps=list(range(0,193,24))
    shortlist=[48,120,192]
    results=[];changes=[];precision=[]
    for name in ('arc','gsm'):
        rr=[r for r in long if r['domain']==name]
        assert len(rr)==32
        print(name,len(rr),'ranks',min(r['rank'] for r in rr),max(r['rank'] for r in rr))
        for row in rr:
            ref=index[key(row)]
            assert row['sha']==ref['sha'] and row['rank']==ref['rank']
            assert row['dtype']=='fp32' and ref['dtype']=='fp16'
            trace=[row['trace'][str(k)] for k in caps]
            for i,k in enumerate(caps):
                item=trace[i];assert item['format'] in (0,1)
                if i and trace[i-1]['ended']:assert trace[i-1]['answer']==item['answer']
                if k in shortlist:
                    fr=ref['trace'][str(k)];agree=fr['path']==item['path']
                    precision.append(dict(domain=name,rank=row['rank'],cap=k,same_path=int(agree),
                         same_answer=int(fr['answer']==item['answer']),fp16=fr['hit'],fp32=item['hit'],
                         used16=fr['used'],used32=item['used']))
            for i,k in enumerate(caps):
                part=trace[:i+1]
                freq=Counter(z['answer'] for z in part)
                top=max(range(i+1),key=lambda j:(freq[part[j]['answer']],j))
                sure=max(range(i+1),key=lambda j:(np.exp(vector(part[j]['branches']['plain'])).max(),j))
                base=bill(row,k)
                extra=0.
                for z in part[:-1]:
                    prev=row['length']+z['used']
                    extra+=flop(row,prev,7+z['cost']-1,4+z['cost']-1)
                h=part[-1]['hit'];prev=part[-2] if i>0 else part[0]
                results.append(dict(domain=name,rank=row['rank'],cap=k,hit=h,was=prev['hit'],
                    review=int(prev['answer']!=part[-1]['answer']),fixed=int(h>prev['hit']),lost=int(h<prev['hit']),
                    confidence=part[sure]['hit'],majority=part[top]['hit'],oracle=max(x['hit'] for x in part),
                    single_tflop=base,all_tflop=base+extra,used=part[-1]['used'],ended=part[-1]['ended']))
            hits=[t['hit'] for t in trace]
            changes.append(dict(domain=name,rank=row['rank'],any=max(hits),end=hits[-1],
                 intermediate=int(max(hits[1:-1]) and not hits[0] and not hits[-1]),
                 exclusive=int(max(hits) and not any(h for c,h in zip(caps,hits) if c in shortlist+[0])),
                 early_lost=int(max(hits)>hits[-1]),hit_to_miss=sum(x>y for x,y in zip(hits,hits[1:])),
                 miss_to_hit=sum(x<y for x,y in zip(hits,hits[1:]))))
        def counts(rs,fields):
            return [sum(r[t] for r in rs) for t in fields.split()]
        for k in caps:
            rs=[r for r in results if r['domain']==name and r['cap']==k]
            print(k,*counts(rs,'hit confidence majority oracle fixed lost review ended'),
                  'TFLOP',*[round(n,2) for n in counts(rs,'single_tflop all_tflop')])
            assert len(rs)==32
        print('any end intermediate exclusive earlyLost 1->0 0->1',counts(
              [r for r in changes if r['domain']==name],'any end intermediate exclusive early_lost hit_to_miss miss_to_hit'))
        for k in shortlist:
            z=[r for r in precision if r['domain']==name and r['cap']==k]
            print('match',k,'paths,answers,fp16,fp32',counts(z,'same_path same_answer fp16 fp32'),'same paths different answers',sum(
                  r['same_path'] and not r['same_answer'] for r in z))
    for end,ls in [('grid',results),('switch',changes),('precision',precision)]:table('results/bw-'+end+'.csv',ls)
if __name__=='__main__':grid(*sys.argv[1:])
