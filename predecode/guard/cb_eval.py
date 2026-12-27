"""Audit every completed HF request, including overshoots, mismatches and failed patterns."""
import csv, json, statistics, sys
from pathlib import Path
import numpy as np
from collections import defaultdict
ARMS=['base','wide','guard','long','serial']
def write(file,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with open(file,'w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=fields);out.writeheader();out.writerows(rows)

def boot(x,y,n=50000):
    x=np.array(x);y=np.array(y)
    i=np.random.default_rng(535374).integers(0,len(x),(n,len(x)))
    r=x[i].sum(1)/y[i].sum(1)
    return dict(total_ratio=x.sum()/y.sum(),median_ratio=float(np.median(x/y)),
                q025=float(np.quantile(r,.025)),q975=float(np.quantile(r,.975)),
                wins=int(sum(x<y)),min_ratio=float(min(x/y)),max_ratio=float(max(x/y)))

def load(file):
    meta=json.loads(file.with_suffix('.json').read_text())
    family=meta['name'][0].split('/')[-1]
    gp=defaultdict(dict)
    for r in csv.DictReader(open(file)):
        for k in 'prompt limit tokens calls positions repairs virtual excess width rows anchors trial order matching exact shared same'.split():
            if r[k]!='':r[k]=int(r[k])
        r['seconds']=float(r['seconds'])
        assert r['tag']==meta['tag']
        assert r['arm'] not in gp[r['trial']]
        gp[r['trial']][r['arm']]=r
    assert sorted(gp)==list(range(1,meta['finished']+1))
    print(family,meta['variant'],len(gp),'of',meta['planned'],'requests',sum(map(len,gp.values())))
    for d in gp.values():
        b=d['base'];w=b['width']
        assert set(d)==set(ARMS if w<=16 else ARMS[:-1])
        assert all(r['same']==int(r['sha']==b['sha']) and r['exact']==int(r['sha']==r['expected']) for r in d.values())
        assert sorted(r['order'] for r in d.values())==list(range(len(d)))
        keys='group trial width rows digits condition limit'.split()
        summary=dict(model=family,tag=b['tag'],device=meta['variant'],**{k:b[k] for k in keys})
        for m,r in d.items():
            assert all(b[k]==r[k] for k in keys)
            assert r['positions']>=r['tokens']>=r['calls']>0
            assert r['shared']<=min(b['tokens'],r['tokens'])
            assert r['matching']<=min(r['limit'],r['tokens'])
            if m=='guard':
                assert r['excess']<=0
                if r['same']:assert r['calls']<=b['calls']
            if m in ('base','guard','wide') and r['condition']=='shift' and r['exact']:
                assert r['calls']==(1+w*(r['rows']-1) if m=='wide' else r['rows'])
            for k in 'calls positions seconds tokens exact matching same shared'.split():summary[m+'_'+k]=r[k]
        summary.update(repairs=d['guard']['repairs'],excess=d['guard']['excess'],
            full_same=int(all(r['same'] for r in d.values())),
            equal_to_limit=int(all(r['shared']>=b['limit'] for r in d.values())),
            triple_same=int(d['wide']['same'] and d['guard']['same']),
            triple_exact=int(b['exact'] and d['wide']['exact'] and d['guard']['exact']),
            overshoots=sum(r['tokens']>b['limit'] for r in d.values()),
            wide_base=d['wide']['seconds']/b['seconds'],wide_guard=d['wide']['seconds']/d['guard']['seconds'])
        yield summary

def run(files):
    detailed=[];timing=[];counts=[]
    for f in files:
        rows=list(load(f));detailed+=rows
        a=[r for r in rows if r['group']=='timing']
        head={k:a[0][k] for k in ('model','tag','device')}
        for mode,group in [('primary',a),('all',rows),('scaling',[r for r in rows if r['group'] in ('scale','longer')]),('controls',[r for r in rows if r['group']=='control'])]:
            sums={k:sum(r[k] for r in group) for k in ('full_same','equal_to_limit','triple_same','triple_exact','overshoots')}
            counts.append(dict(**head,set=mode,n=len(group),**sums,
                excess=max(r['excess'] for r in group),
                base_over=sum(r['base_tokens']>r['limit'] for r in group),
                wide_over=sum(r['wide_tokens']>r['limit'] for r in group),
                guard_over=sum(r['guard_tokens']>r['limit'] for r in group),
                long_over=sum(r['long_tokens']>r['limit'] for r in group)))
            if mode in ('primary','all'):print(' ',mode,len(group),sums)
        for m,new in [('wide','base'),('wide','guard'),('guard','base'),('guard','long'),('guard','serial'),('wide','serial')]:
            t=boot([r[m+'_seconds'] for r in a],[r[new+'_seconds'] for r in a])
            rec=dict(**head,num=m,den=new,n=len(a),a_seconds=sum(r[m+'_seconds'] for r in a),
                     b_seconds=sum(r[new+'_seconds'] for r in a),
                     a_calls=sum(r[m+'_calls'] for r in a),b_calls=sum(r[new+'_calls'] for r in a),**t)
            timing.append(rec)
            if new in ('base','guard'):print(' ',m,new,'sum %.3f [%.3f %.3f] median %.3f'%(t['total_ratio'],t['q025'],t['q975'],t['median_ratio']))
        for r in rows:
            if r['digits']=='714' and (r['width'] in [10,48,64]):
                print(' ',r['condition'],r['width'],r['triple_exact'],[(r[m+'_calls'],round(r[m+'_seconds'],3)) for m in ['base','wide','guard','long']])
    for key,rows in [('requests',detailed),('timings',timing),('audit',counts)]:
        write('results/cb-'+key+'.csv',rows)
if __name__=='__main__':
    files=[f for name in (sys.argv[1:] or ['cbcheck','cbgpu']) for f in sorted(Path('data',name).glob('cb-*.csv'))]
    run(files)
