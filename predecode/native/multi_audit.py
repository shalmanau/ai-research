"""Independent reconstruction of the calibration grid and the cross-model decision rule in BG."""
import sys,json,math,csv
from pathlib import Path
import numpy as np
SEEDS=[466418,992234,811205,711281]
SCALES=[.5,2.,4.,8.,12.,16.,24.,32.,48.,64.,96.,-8.,-24.,-48.]
SELECT={'dial':('first','noise_kl'),'baseline':('noise','noise_kl'),'blind':('first','first_loss')}
ARMS=['full','raw','leading','repeat','hcd','zcd','taps','proportional','first','rest','dial','baseline','blind','sham','mirror']
EMPTY=('',-1,-1,0.,0.)
def rows(p):
    with open(p) as f:return list(csv.DictReader(f))
def write(dest,rs):
    if rs:
        with dest.open('w') as f:w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
def bf16(x):
    # Round-to-nearest-even via the high and low halfwords, independently of torch.
    u=int(np.float32(x).view('uint32'));z=(u+32767+((u>>16)&1))&0xffff0000
    return float(np.array(z,'uint32').view('float32'))
def loc(r):return r['key'],int(r['r']),int(r['c'])
def tweak(r):return (*loc(r),float(r['w']),float(r['v']))
def selection(d,quick=False):
    m=json.loads((d/'selected.json').read_text())
    assert m['K']==math.floor(.8*m['L']+.5) and m['seeds']==SEEDS
    grad=rows(d/'grad.csv');leaders=rows(d/'leaders.csv')
    grid=rows(d/'grid.csv');by_branch={};winners=[]
    assert len(grad)==16*m['core'] and len(leaders)==8 and len(grid)==m['steps']
    assert all(np.isfinite([float(v[k]) for k in ('w','scale','score','grad','start')]).all() for v in grad)
    for branch in ('first','noise'):
        seen=set();valid=[EMPTY];by_branch[branch]=valid
        for typ in ('up','gate'):
            for criterion in ('relative','absolute'):
                pool=[r for r in grad if (r['branch'],r['typ'],r['label'])==(branch,typ,criterion)]
                assert len(pool)==m['core']*2
                for r in pool:
                    score=abs(np.float32(float(r['grad']))*np.float32(float(r['w']) if criterion=='relative' else 1))
                    assert np.isclose(score,float(r['score']),rtol=1.e-6,atol=1.e-18)
                leader=min((r for r in pool if loc(r) not in seen),key=lambda r:(-float(r['score']),*loc(r)))
                winners.append(leader)
                seen.add(loc(leader));w=float(leader['w']);sigma=float(leader['scale'])
                signed=math.copysign(max(abs(w),sigma),float(leader['grad']))
                for s in ([24.,-24.] if quick else SCALES):
                    valid.append((*loc(leader),w,bf16(w-s*signed)))
    assert leaders==winners
    ordered=list(dict.fromkeys(by_branch['first']+by_branch['noise']))
    assert len(grid)==len(ordered) and [tweak(r) for r in grid]==ordered
    for i,r in enumerate(grid):
        assert np.isfinite([float(r['first_loss']),float(r['noise_kl'])]).all()
        for key in by_branch:assert int(r[key])==int(ordered[i] in by_branch[key])
    record=[]
    for arm,(b,score) in SELECT.items():
        w=min((r for r in grid if int(r[b])),key=lambda r:float(r[score]))
        assert tweak(m['policy'][arm])==tweak(w)
        record.append(dict(model=m['tag'],arm=arm,L=m['L'],K=m['K'],steps=len(grid),search_time=m['seconds'],
                           key=w['key'],r=w['r'],c=w['c'],before=w['w'],after=w['v'],
                           noise0=grid[0]['noise_kl'],noise=w['noise_kl'],single0=grid[0]['first_loss'],single=w['first_loss']))
    return m,record
def diagnostic(x):
    return float(x[1]),float(x[2]),float(x[3])
def audit(d,quick=False):
    m,s=selection(d,quick)
    spec=m['policy']['dial']
    info=json.loads((d/'input.json').read_text())
    if spec['key']:
        a=info['sham'];b=info['mirror'];step=spec['v']-spec['w']
        assert loc(b)==loc(spec) and loc(a)!=loc(spec) and a['key']==spec['key']
        assert a['v']==bf16(a['w']+step) and b['v']==bf16(spec['w']-step)
    else:assert tweak(info['mirror'])==tweak(info['sham'])==EMPTY
    rows=[];effects=[];by_arm={}
    tag=m['tag']
    for domain in (['test'] if quick else ['test','news']):
        with np.load(d/(domain+'.npz'),allow_pickle=False) as t:
            assert list(t['methods'])==ARMS
            z=t['stats'].astype(float);err=t['rel']
        n=z.shape[1];r=info[domain]
        assert len(r['sha'])==64 and len(set(a for a,_,_ in r['origin']))==len(r['origin'])==n
        assert z.shape==(len(ARMS),1 if quick else 16,7 if quick else 123,4)
        assert np.isfinite(z).all() and np.isfinite(err).all() and max(err)<.001
        assert np.isin(z[:,:,:,:2],[0.,1.]).all() and (z[0,:,:,0]==1).all()
        assert z[:,:,:,2].min()>=0 and z[:,:,:,3].min()>-1.e-5 and abs(z[0,:,:,3]).max()<1.e-5
        a=z.mean(2)
        out=dict(zip(ARMS,z.mean((1,2))))
        raw=out['raw'];assert raw[3]>0
        prefix=dict(model=tag,domain=domain,blocks=n,positions=z.shape[1]*z.shape[2],data_sha=r['sha'],K=m['K'],L=m['L'],max_rel=max(err))
        for method,value in out.items():
            orig,score,nll,kl=value
            r=dict(**prefix,method=method,matching=orig,accuracy=score,nll=nll,kl=kl,
                   nll_gain=raw[2]-nll,accuracy_pp=100.*(score-raw[1]),kl_fraction=1-kl/raw[3])
            rows.append(r);by_arm[domain,method]=r
        if not quick:
            gen=np.random.default_rng(411838)
            p=gen.multinomial(n,[1/n]*n,20000)/n
            med=np.einsum('qn,bnd->bqd',p,a,optimize=True)
            j=ARMS.index('dial');base=ARMS.index('raw')
            for i,ref in enumerate(ARMS):
                if i==j:continue
                delta=(med[i]-med[j])
                vals=np.column_stack([-100*delta[:,1],delta[:,2],delta[:,3]/med[base,:,3]])
                point=out[ref]-out['dial']
                g=np.array([-100.*point[1],point[2],point[3]/raw[3]])
                lo,hi=np.quantile(vals,[.025,.975],axis=0)
                for k,what in enumerate(('accuracy_pp','nll_gain','fraction_vs_raw')):
                    effects.append(dict(model=tag,domain=domain,method='dial',reference=ref,measure=what,
                                        mean=g[k],lo=lo[k],hi=hi[k],n_win=int(((a[i,:,1 if k==0 else k+1]-a[j,:,1 if k==0 else k+1])*(-1 if k==0 else 1)>0).sum())))
        print(tag,domain,'KL fraction, NLL gain',*[key+' '+str(tuple(round(by_arm[domain,key][x],4) for x in ('kl_fraction','nll_gain'))) for key in SELECT],flush=True)
    return s,rows,effects,by_arm

def report(tables,parts):
    forecast=rows('results/first-forecast.csv')
    main=sorted((r['model'] for r in forecast if r['group']=='main'),key=lambda a:-float(next(x['s'] for x in forecast if x['model']==a)))
    assert len(main)==10 and main[:5]==['5x4','4x5','2_2x9_0','2_3x6_0','1_3x6_1']
    groups={'largest':main[:5],'ten':main,'lower':main[5:],'lee':['lee','lee4'],
            'three':[r['model'] for r in forecast if r['group']=='other' and int(r['depth'])==3],'pilot':['2x10']}
    domains=['test','news']
    result={}
    part_rows=[]
    for group,names in groups.items():
        if not set(names)<=set(tables):continue
        targets={}
        def data(method,key):
            return np.array([[tables[x][d,method][key] for d in domains] for x in names])
        for method in ARMS:
            shares=data(method,'kl_fraction');delta=data(method,'nll_gain')
            good=(shares>=.25)&(delta>0)
            targets[method]=[x for ok,x in zip(good.all(1),names) if ok]
            for j,label in enumerate([*domains,'both']):
                def reduce(x):
                    return x[:,j] if j<2 else x.mean(1)
                part_rows.append(dict(group=group,method=method,domain=label,n=len(names),
                       meets=int(good[:,j].sum()) if j<2 else int(good.all(1).sum()),
                       mean_fraction=float(reduce(shares).mean()),median_fraction=float(np.median(reduce(shares))),
                       mean_nll_gain=float(reduce(delta).mean()),accuracy_pp=float(reduce(data(method,'accuracy_pp')).mean()),
                       matching=float(reduce(data(method,'matching')).mean())))
        rel=data('dial','kl_fraction')-data('baseline','kl_fraction')
        ns=len(targets['dial']);med=np.median(rel,axis=0)
        record=dict(models=names,both=targets,median_advantage_by_domain=med.tolist(),median_paired_domain_mean=float(np.median(rel.mean(1))))
        if group=='largest':
            record.update(four_of_five=ns>=4,advantage_both=bool((med>=.10).all()),
                    advantage_average_and_positive=bool((med>0).all() and np.median(rel.mean(1))>=.10))
        if group=='ten':record.update(seven_of_ten=ns>=7)
        result[group]=record
        print(group,ns,'/',len(names),np.round(med,4),'vs direct calibration')
    return result,part_rows
def main():
    if 'quick' in sys.argv:
        s,a,_,_=audit(Path('reports/native/bg-quick/lee'),True)
        print('quick',len(s),len(a))
        print(selection(Path('reports/native/group-2x10'))[1])
        return
    parts=sys.argv[1:] or ['multia','primem','multib','latem','extram']
    selections=[];scores=[];effects=[];tables={}
    for part in parts:
        root=Path('data')/part
        assert root.exists(),root
        if (root/'unfinished.json').exists():assert json.loads((root/'unfinished.json').read_text())==[]
        for d in sorted(root.glob('*/selected.json')):
            s,a,e,out=audit(d.parent)
            n=d.parent.name;assert n==s[0]['model'] and n not in tables
            selections+=s;scores+=a;effects+=e;tables[n]=out
    assert len(tables)==sum(dict(multia=1,primem=5,multib=1,latem=6,extram=6)[p] for p in parts)
    summary,groups=report(tables,parts)
    stem='bg' if len(parts)==5 else 'bg-'+'-'.join(parts)
    for k,data in [('selections',selections),('scores',scores),('effects',effects),('groups',groups)]:
        write(Path(f'results/{stem}-{k}.csv'),data)
    Path(f'results/{stem}-tests.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
if __name__=='__main__':main()
