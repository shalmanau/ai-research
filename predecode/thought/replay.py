"""Numerical comparison of the out-of-pilot CPU trials. Does not fit a policy."""
from pathlib import Path
import gzip,json
from collections import Counter
import numpy as np
from thought.score import table

def direct(name):
    records={}
    for path in sorted(Path('data',name).glob('bt-*.json.gz')):
        obj=json.loads(gzip.decompress(path.read_bytes()))
        m=obj['metadata']
        assert m['dtype']=='fp32' and m.get('suffix_cache_version',1)==(2 if name=='btreplay' else 1)
        for rec in obj['records']:
            k=rec['domain'],rec['rank']
            assert rec['split']=='train' and k not in records
            records[k]=rec
    assert set(records)=={(d,i) for d in ['arc','gsm'] for i in range(512,528)},(name,len(records))
    return records

def run():
    old,new=map(direct,['btdirect','btreplay'])
    allrows=[]
    for dk in sorted(new):
        a,b=(source[dk] for source in [old,new])
        assert (a['id'],a['sha'])==(b['id'],b['sha'])
        for c in ('48','120','192'):
            x,y=a['trace'][c],b['trace'][c]
            err=max(np.abs(np.array(z['log'])-y['branches'][arm]['log']).max() for arm,z in x['branches'].items())
            row=dict(domain=a['domain'],rank=a['rank'],cap=c,path_diff=int(x['path']!=y['path']),
                     max_logp_diff=err,first_diff=int(x['rawfirst']!=y['rawfirst']),
                     full_diff=int(x['answer']!=y['answer']),format_diff=int(x['format']!=y['format']),
                     hit_diff=int(x['hit']!=y['hit']),new_format=y['format'])
            allrows.append(row)
    for d in ('arc','gsm'):
        for cap in ('48','120','192'):
            r=[item for item in allrows if item['cap']==cap and item['domain']==d]
            print(d,cap,len(r),'maxlog',max(item['max_logp_diff'] for item in r),{key:sum(item[key] for item in r)
                  for key in ('path_diff','first_diff','full_diff','format_diff','hit_diff','new_format')})
    table('results/bt-replay.csv',allrows)
if __name__=='__main__':run()
