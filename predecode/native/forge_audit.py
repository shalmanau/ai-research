"""Independent checks for unbundled policy grids, fitted noise baselines and randomized generation times."""
import csv,json,hashlib,collections,math
from pathlib import Path
import numpy as np
HOME=Path('data/nforge')
def read(p):
    with open(p) as f:return list(csv.DictReader(f))
def export(p,records):
    assert records
    with open(p,'w') as f:w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
def inspect_summary(p):
    table=read(p)
    by_file=collections.defaultdict(list)
    for r in table:by_file[r['piece']].append(r)
    assert set(by_file)==set(q.name for q in p.parent.glob('piece-*.npz'))
    for file,items in by_file.items():
        with np.load(p.with_name(file),allow_pickle=False) as archive:z=archive['stats'].astype('d')
        assert z.ndim==4 and list(range(len(z)))==[int(r['item']) for r in items]
        assert np.isin(z[...,:2],[0.,1.]).all() and np.isfinite(z).all() and z[...,2].min()>=0 and z[...,3].min()>-1.e-5
        a=z.mean((1,2))
        for y,r in zip(a,items):
            assert int(r['sequences'])==z.shape[1] and int(r['positions'])==z.shape[1]*z.shape[2]
            target=[float(r[k]) for k in ('agree','accuracy','nll','kl','ppl')]
            np.testing.assert_allclose([100*y[0],100*y[1],y[2],y[3],math.exp(y[2])],target,rtol=1e-8,atol=1e-8)
    return table
def consistency():
    atlas=[];grid=[];summary=[]
    for p in sorted(HOME.rglob('summary.csv')):
        stage=p.relative_to(HOME).parts[0]
        rs=inspect_summary(p)
        print(stage,len(rs),sum(int(r['positions']) for r in rs),'measured positions (incl. repeats)',flush=True)
        for r in rs:
            atlas.append(dict(stage=stage,**r))
        if not stage.startswith('distill'):continue
        model=rs[0]['model']
        assert all(r['model']==model for r in rs)
        full=next(r for r in rs if r['treatment']=='full')
        assert float(full['kl'])<1.e-6 and float(full['agree'])==100
        for k in sorted({int(r['k']) for r in rs}):
            if k==int(full['k']):continue
            table={r['treatment']:r for r in rs if int(r['k'])==k}
            assert len(table)==sum(int(r['k'])==k for r in rs)
            raw=table['raw']
            f=lambda r,n:float(table[r][n])
            for nm,r in table.items():
                kl=f(nm,'kl')
                grid.append(dict(model=model,L=int(full['k']),k=k,method=nm,group=r['method'],positions=int(r['positions']),kl=kl,nll=f(nm,'nll'),
                          accuracy=f(nm,'accuracy'),agreement=f(nm,'agree'),delta_acc=f(nm,'accuracy')-f('raw','accuracy'),
                          nll_drop=f('raw','nll')-f(nm,'nll'),fraction=1.-kl/f('raw','kl')))
            main='noise-separate-64-12348'
            extra=lambda key:f(key,'kl') if key in table else None
            b=min((t for t in table if table[t]['method']=='control' and t not in ('reverse','other-order','exchange','first-only','others-only','same-regular','same-first','replace-position')),key=lambda t:f(t,'kl'))
            alternatives=[r for r in table if r.startswith('noise-separate-64-')]
            summary.append(dict(model=model,L=int(full['k']),k=k,raw=f('raw','kl'),lead=f('leading','kl'),repeat=f('repeat','kl'),
                       shared=extra('noise-shared-64-12348'),separate=f(main,'kl'),train=extra('train-separate-64-12348'),
                       constant=extra('one-separate-64-12348'),first=extra('first-only'),others=extra('others-only'),exchange=extra('exchange'),
                       reduction=1.-f(main,'kl')/f('raw','kl'),nll_gain=f('raw','nll')-f(main,'nll'),
                       acc_gain=f(main,'accuracy')-f('raw','accuracy'),best_control=b,minimum=f(b,'kl'),replicates=len(alternatives),
                       lo_kl=min(f(r,'kl') for r in alternatives),hi_kl=max(f(r,'kl') for r in alternatives)))
    export('results/forge-grid.csv',atlas)
    export('results/forge-distill.csv',grid)
    export('results/forge-matched.csv',summary)
def timing():
    rows=read(HOME/'fixed/greedy.csv')
    methods=('native','early','lead','radius','schedule')
    assert set(r['name'] for r in rows)==set(methods)
    output=[]
    for batch,prefill in [(1,128),(1,512),(8,128),(8,512)]:
        def collect(name):
            a=sorted([r for r in rows if r['name']==name and int(r['batch'])==batch and int(r['prefix'])==prefill],key=lambda r:int(r['rep']))
            assert [int(r['rep']) for r in a]==list(range(9))
            for r in a:
                n=int(r['extra'])
                assert n==24 and r['device']=='Tesla T4' and r['dtype']=='torch.float32'
                assert int(r['kv_bytes'])==2*2*3*128*4*batch*(prefill+n)*int(r['k'])
                assert abs(float(r['prefill_ms'])+float(r['decode_ms'])-float(r['end_to_end_ms']))<1.e-6
                assert abs(1000.*n*batch/float(r['decode_ms'])-float(r['tokens_per_second']))<1.e-5
            return a
        baseline=collect('native')
        for method in methods:
            a=collect(method)
            z=dict(batch=batch,prefix=prefill,decode=24,method=method,reps=9,
                   trajectories=len(set(r['digest'] for r in a)),kv_bytes=a[0]['kv_bytes'])
            for metric in ('prefill_ms','decode_ms','end_to_end_ms','tokens_per_second'):
                x=np.array([float(r[metric]) for r in a])
                z[metric]=np.median(x);z[metric+'_q1'],z[metric+'_q3']=np.quantile(x,[.25,.75])
                if metric.endswith('ms'):
                    y=np.array([float(r[metric]) for r in baseline])
                    z[metric+'_speed']=np.median(y)/np.median(x)
                    z[metric+'_wins']=int((x<y).sum())
            output.append(z)
    export('results/nforge-speeds.csv',output)
    print('verified',len(rows),'timings',max(q['trajectories'] for q in output),'distinct traces per setting')
    print('lead end-to-end factors',[round(float(q['end_to_end_ms_speed']),4) for q in output if q['method']=='lead'])
if __name__=='__main__':timing();consistency()
