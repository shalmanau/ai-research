"""BN. Validate all task packets and clock measurements independent of the inference implementation."""
from compare_tasks import itemize,draws,table,test as check_items
from pathlib import Path
import numpy as np
import hashlib,json,sys,csv,itertools

SOURCE=Path('data/ourobench')
PLAN=json.loads(Path('reports/native/ourdata/contract.json').read_text())
N=25000
REFS=['full','raw3','last1','next7','repeat','do-early','H2','H2at4']
MINDS=['H1','H3','pos1']

def load(root,key):
    with np.load(root/(key+'-0.npz')) as file:x={k:file[k] for k in file}
    c=PLAN[key]
    assert len(x['index'])==c['count'] and x['token'].shape[1]==c['positions']
    assert x['length'].sum()+x['prefix'].sum()==c['tokens']
    assert not x['cut'].any() and (x['prefix']+x['length']).max()==c['maxlen']
    assert len(np.unique(x['index']))==c['tasks']
    methods,blocks,v=itemize(x,key)
    assert len(np.unique(blocks))==c['groups'] and methods==REFS+(MINDS if key=='lambada' else [])
    if key=='lambada':
        assert np.array_equal(np.sort(x['index']),np.arange(c['tasks']))
        groups=json.loads(Path('reports/native/ourdata/roundtrip.json').read_text())[key]
        blocks=blocks.copy()
        for dup in groups['duplicates']:
            for j in dup[1:]:blocks[j]=blocks[dup[0]]
        order=np.argsort(x['index'])
        starts=np.cumsum(x['length'])-x['length']
        v['first']=(100.*x['token'][:,starts[order],1].T,np.ones(len(order)))
    if key in ['arc','hella','easy']:
        # Reconstruct separately with a loop over items, comparing all choices in integer order.
        indices=np.argsort(x['index']*100+x['choice'])
        byitem=np.split(indices,np.flatnonzero(np.diff(x['index'][indices]))+1)
        for tag,w in [('sum',np.ones(len(indices))),('char',x['chars']),('tok',x['length'])]:
            decisions=np.stack([x['choice'][ix[(x['metrics'][ix,:,0]/w[ix,None]).argmin(0)]] for ix in byitem])
            truth=np.array([x['target'][ix[0]] for ix in byitem])
            assert np.array_equal(v['acc_'+tag][0],100*(decisions==truth[:,None]))
    return methods,blocks,v

def intervals(z,family=8):
    a,b,c,d=np.quantile(z[1:],[.025/family,.025,.975,1-.025/family])
    return dict(value=z[0],lo=b,hi=c,simlo=a,simhi=d)

def report(key,methods,blocks,values,n=N):
    est,bs=draws(values,blocks,n,108519)
    allstats=np.concatenate((est[None],bs))
    assert np.isfinite(allstats).all()
    scores=[];effects=[];primary=[]
    for j,(k,(v,w)) in enumerate(values.items()):
        meta=dict(task=key,n=len(blocks),groups=len(set(blocks)),metric=k,weight=int(w.sum()),draws=n)
        source={h:allstats[:,j,i] for i,h in enumerate(methods)}
        def delta(a,b):
            return source[a]-source[b]
        for name,val in source.items():scores.append(dict(**meta,method=name,**intervals(val)))
        combos=[('H2',r) for r in methods if r!='H2']+[('full','raw3'),('H2at4','H2'),('repeat','raw3')]
        for p,q in combos:
            sign=-1. if k.startswith(('nll','kl')) else 1.
            diff=(v[:,methods.index(p)]-v[:,methods.index(q)])*sign
            effects.append(dict(**meta,a=p,b=q,better=int((diff>0).sum()),worse=int((diff<0).sum()),
                            **intervals(delta(p,q))))
        shift=delta('full','raw3')-delta('H2at4','H2')
        effects.append(dict(**meta,a='full-raw3',b='H2at4-H2',better='',worse='',**intervals(shift)))
        if k==dict(lambada='exact_word',human='nll_tok',mbpp='nll_tok').get(key,'acc_char'):
            print(key,k,{s:round(v[0],5) for s,v in source.items()},flush=True)
        if key!='lambada':continue
        targets={}
        if k=='exact_word':
            targets['gain_at_least_ten_pp']=delta('H2','raw3')-10
            targets['more_than_half']=delta('H2','raw3')-.5*delta('full','raw3')
            targets['beats_extrapolation']=delta('H2','repeat')
            targets['conventional_fourth_helps']=delta('full','raw3')
            targets['advanced_fourth_hurts']=delta('H2','H2at4')
        elif k=='nll_tok':
            targets['lower_than_raw']=delta('raw3','H2')
            targets['conventional_fourth_helps']=delta('raw3','full')
            targets['advanced_fourth_hurts']=delta('H2at4','H2')
        for q,z in targets.items():
            r=intervals(z)
            primary.append(dict(**meta,goal=q,**r,positive=int(r['value']>0),confirmed=int(r['simlo']>0)))
            print(k,q,np.round([r[h] for h in ['value','simlo','simhi']],5),flush=True)
    return scores,effects,primary

def timing(file,quick=False):
    records=list(csv.DictReader(open(file)))
    schedules=sorted({(int(r['batch']),int(r['prefix']),int(r['extra'])) for r in records})
    size=2 if quick else 9
    assert len(schedules)==(2 if quick else 4)
    if not quick:assert schedules==[(1,64,16),(1,512,16),(8,128,16),(8,512,16)]
    output=[]
    for b,T,future in schedules:
        batch=[r for r in records if int(r['batch'])==b and int(r['prefix'])==T]
        assert len(batch)==size*4
        for i in range(size):
            times=[int(r['order']) for r in batch if int(r['repeat'])==i]
            assert sorted(times)==list(range(4))
        for r in batch:
            assert abs(float(r['total'])-float(r['first'])-float(r['continuation']))<1e-8
            if not quick:
                num=(4 if r['mode']=='full' else 3)*28*2*b*6*(T+future)*64*4
                assert int(r['kv'])==num and int(r['allocated_peak'])>num
        modes=['full','raw','lead','cached']
        for field in ['first','continuation','total','kv','allocated_peak']:
            obs={}
            for name in modes:
                rr=sorted([r for r in batch if r['mode']==name],key=lambda r:int(r['repeat']))
                assert [int(r['repeat']) for r in rr]==list(range(size))
                obs[name]=np.array([float(r[field]) for r in rr])
            if field=='kv':assert np.all(obs['lead']==.75*obs['full'])
            for name,v in obs.items():
                med=np.median(v)
                output.append(dict(batch=b,prefix=T,extra=future,field=field,mode=name,n=size,median=med,min=v.min(),max=v.max(),
                    full_over_method=np.median(obs['full'])/med if med else '',
                    paired_ratio=np.median(obs['full']/v) if med else '',cheaper=int((v<obs['full']).sum())))
                if name=='lead' and field=='total':print('time',b,T,round(np.median(obs['full'])/med,5))
    return output

def checks(root):
    names=json.loads((root/'bn-files.json').read_text())
    for name,dg in names.items():
        assert Path(name).name==name and hashlib.sha256((root/name).read_bytes()).hexdigest()==dg
    x=json.loads((root/'bn-check.json').read_text())
    assert x['inputs']==PLAN
    for v in x['devices'].values():
        assert max(v['literal'].values())<.0004
        assert len(v['cached'])==12
        for r in v['cached']:assert not r['changed'] and r['rel']<3.e-4
        print(v['device'],'reference max',max(v['literal'].values()),'cache max',max(r['rel'] for r in v['cached']))
def test():
    # Compare against an independently prepared LAMBADA subset, with coalesced rows.
    x=np.load('data/nforge/testwords/lambada-0.npz')
    labels,blocks,values=itemize(x,'lambada')
    pos=['full','raw-2','raw-1','hcd-2','repeat-2','zcd-2','pre-2','pre-1']
    idx=[labels.index(k) for k in pos]
    q={key:(a[:225,idx],b[:225]) for key,(a,b) in values.items()}
    blocks=blocks[:225];blocks[-1]=blocks[0]
    scores,effects,gates=report('lambada',REFS,blocks,q,1000)
    assert len(gates)==8 and len(scores)==8*len(q)
    main=next(x for x in effects if x['metric']=='exact_word' and x['a']=='H2' and x['b']=='raw3')
    assert abs(main['value']-100.*(main['better']-main['worse'])/225)<1.e-9
    assert abs(gates[0]['value']-(main['value']-10))<1.e-9
    assert len(timing('cache/bn/ouro-time.csv',True))==40
    print('sample used for software checks only, no IFM outcomes')
def main():
    checks(SOURCE)
    table('results/bn-timings.csv',timing(SOURCE/'ouro-time.csv'))
    rows=[];effects=[];primary=[]
    for key in PLAN:
        a,b,c=report(key,*load(SOURCE,key))
        rows+=a;effects+=b;primary+=c
    assert len(primary)==8
    for label,q in [('models',rows),('effects',effects),('tests',primary)]:table('results/bn-'+label+'.csv',q)
if __name__=='__main__':test() if '--test' in sys.argv else main()
