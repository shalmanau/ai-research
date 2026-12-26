"""Audit long-context radial-time interventions by complete excerpts."""
from panel_stats import *
def read(bundle,tag,tiny=False):
    with np.load(bundle/(tag+'.npz'),allow_pickle=False) as g:
        out=dict(zip(g['keys'],g['stats']))
        assert len(out)==len(g['keys'])
    text=tag.split('-')[0];suffix='-' in tag
    metadata=json.load(open(bundle/(text+'.json')))
    frozen=json.load(open('reports/native/long-data/'+text+'.json'))
    assert metadata==frozen
    n=len(metadata['segments']) if not tiny else 1
    start=4 if not suffix else (15 if tiny else 1536)
    right=19 if tiny else 2047
    assert len(out)==(13 if not suffix else 31)
    for name,value in out.items():convert(value,(n,right-start))
    assert np.abs(out['raw-10'][...,3]).max()<2.e-5
    lines=list(csv.DictReader(open(bundle/(tag+'.csv'))))
    for r in lines:
        lo=int(r['left']);hi=int(r['right']);v=out[r['method']][:,lo-start:hi-start]
        assert int(r['sequences'])==n and int(r['positions'])==n*(hi-lo)
        a=v.mean((0,1),dtype='d')*[100.,100.,1.,1.]
        b=[float(r[q]) for q in ('agree','accuracy','nll','kl')]
        np.testing.assert_allclose(a,b,atol=2e-8)
    print(tag,n,'verified',len(lines),'aggregate rows')
    return out,start,n
def band(data,offset,left,right):
    return {k:convert(x[:,left-offset:right-offset],(len(x),right-left)) for k,x in data.items()}
def recovery(scores,draws,name='lead-8',ref='raw-8'):
    a0=scores[ref][:,3];b0=scores[name][:,3]
    assert min(draws@a0)>0
    return 1-b0.sum()/a0.sum(),1-(draws@b0)/(draws@a0)
def merge(folder=Path('data/distant'),smoke=False):
    scans=[];ratios=[];diffs=[];primary=[]
    for src in (['ru'] if smoke else ['pg','ru']):
        words,start,n=read(folder,src,smoke)
        queries,qstart,nq=read(folder,src+'-query',smoke);assert nq==n
        for key in ('raw-10','raw-8','virtual-8','virtual-10'):
            assert np.array_equal(words[key][:,qstart-start:],queries[key])
        draws=counts(n,seed=6311)
        if smoke:
            names=band(words,start,4,19)
            print('AQ verification example',recovery(names,draws)[0])
            return
        edges=[4,16,32,64,127,256,512,1024,1536,2047]
        cuts=list(zip(edges,edges[1:]))+[(4,127),(4,2047),(1024,2047)]
        for lo,hi in cuts:
            label=f'{src}/{lo}-{hi}'
            names=band(words,start,lo,hi)
            scans.extend(summary(label,names,draws,n*(hi-lo)))
            for method in names:
                if method.startswith('raw'):continue
                ctrl='raw-7' if method=='lead-7' else 'raw-8'
                if method!='virtual-10':
                    F,Fb=recovery(names,draws,method,ctrl)
                    a,b=bounds(Fb)
                    ratios.append(dict(src=src,left=lo,right=hi,method=method,ref=ctrl,share=F,lo=a,hi=b))
                if (lo,hi) in [(4,127),(1024,2047),(4,2047)]:
                    for alt in (ctrl,'raw-10','raw-9'):
                        diffs.extend(effect(label,names,draws,method,alt))
        a=band(words,start,4,127);b=band(words,start,1024,2047)
        early,e=recovery(a,draws);late,l=recovery(b,draws)
        assert e.min()>0
        low,high=bounds(l/e)
        avg=[q for q in effect(src,b,draws,'lead-8','raw-8') if q['metric']=='nll'][0]
        r=dict(src=src,segments=n,near=early,far=late,retained=late/early,lo=low,hi=high,
           nll_drop=avg['improve'],nll_low=avg['lo'],nll_high=avg['hi'],passes=int(late/early>=.5 and avg['lo']>0))
        primary.append(r)
        print('transfer',r)
        qdata=band(queries,qstart,qstart,2047)
        scans.extend(summary(src+'/suffix',qdata,draws,n*511))
        for p,k in [(8,10),(10,8),(6,10)]:
            main=f'{p}-{k}-repeat-active'
            for v in qdata:
                if v.startswith(f'{p}-{k}-') or v in ('raw-10','raw-8','virtual-8','virtual-10'):
                    if v!=main:diffs.extend(effect(src+'/suffix',qdata,draws,main,v))
            F,Fb=recovery(qdata,draws,main,f'{p}-{k}-repeat-old')
            a,b=bounds(Fb)
            ratios.append(dict(src=src,left=1536,right=2047,method=main,ref=f'{p}-{k}-repeat-old',share=F,lo=a,hi=b))
            print('switch',src,p,k,'KL drop vs old',np.round([F,a,b],5))
    for name,out in [('primary',primary),('trace',scans),('paired',diffs),('shares',ratios)]:save('results/aq-'+name+'.csv',out)
def benchmark(folder=Path('data/distant')):
    table=list(csv.DictReader(open(folder/'query-speed.csv')))
    startup=list(csv.DictReader(open(folder/'slot-cost.csv')))
    stats=[]
    for p in (128,512,1536):
        methods=sorted({r['name'] for r in table if int(r['prefix'])==p})
        assert len(methods)==11
        def values(m):
            rows=[r for r in table if int(r['prefix'])==p and r['name']==m]
            rows.sort(key=lambda r:int(r['rep']))
            assert [int(r['rep']) for r in rows]==list(range(9))
            assert all(int(r['queries'])==24 and int(r['batch'])==1 for r in rows)
            return rows
        for m in methods:
            a=values(m)
            assert all(len(set(r[key] for r in a))==1 for key in ['kv_bytes','constant_bytes','prefix_calls','query_calls'])
            for col in ['prefill_ms','decode_ms','total_ms']:
                X=lambda obs:np.array([float(r[col]) for r in obs])
                y=X(a)
                for ref in ('original-10','10-10-repeat-bare'):
                    z=X(values(ref))
                    stats.append(dict(prefix=p,method=m,ref=ref,metric=col,n=len(a),med_ms=np.median(y),
                      relative=np.median(z)/np.median(y),paired_median=np.median(z/y),
                      fastest=y.min(),slowest=y.max(),faster_trials=(z>y).sum(),
                      prefix_calls=a[0]['prefix_calls'],query_calls=a[0]['query_calls'],
                      kv_bytes=a[0]['kv_bytes'],table_bytes=a[0]['constant_bytes'],different_results=len(set(r['digest'] for r in a))))
    save('results/aq-speed.csv',stats)
    print('one-time signal',np.median([float(x['elapsed_ms']) for x in startup[1:]]),'ms')
if __name__=='__main__':
    if 'smoke' in sys.argv:merge(Path('reports/native/longtrial'),True)
    else:merge();benchmark()
