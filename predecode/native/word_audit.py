"""BJ. Paired, cluster-aware validation of word readout and identical-text interventions.

Run from the root with 'python native/word_audit.py'. The --test run uses
a small development packet and a hand-calculated bootstrap sanity check.
"""
from pathlib import Path
import numpy as np
import csv, sys, json, hashlib, argparse

OUT=Path('results')
PLAN=json.loads(Path('reports/native/wordpath/fixed.json').read_text())
NREP=20000

def save(file,lines):
    assert lines and all(set(r)==set(lines[0]) for r in lines)
    with file.open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(lines[0]))
        wr.writeheader()
        wr.writerows(lines)
    print(file,len(lines),'rows',flush=True)

def grouped(group,array,draws=20000,seed=51173):
    """First row contains the original total, subsequent rows are cluster bootstrap totals."""
    _,inv=np.unique(group,return_inverse=True)
    b=np.zeros((1+inv.max(),array.shape[1]),np.float64)
    np.add.at(b,inv,array)
    n=len(b)
    rng=np.random.default_rng(seed)
    answer=[b.sum(0,keepdims=True)]
    for start in range(0,draws,256):
        count=min(draws-start,256)
        index=rng.integers(0,n,(count,n))+np.arange(count)[:,None]*n
        weights=np.bincount(index.ravel(),minlength=count*n).reshape(count,n)
        answer.append(weights@b)
    return np.concatenate(answer,0)

def bound(v,sign=1,tests=1):
    assert sign in [1,-1] and tests>=1
    finite=np.isfinite(v[1:])
    assert np.isfinite(v[0]) and finite.mean()>.99
    tail=.025/tests
    lo,hi,simlo,simhi=np.quantile(v[1:][finite],[.025,.975,tail,1-tail])
    return dict(delta=v[0],lo=lo,hi=hi,tests=tests,simlo=simlo,simhi=simhi,
                desired=sign,strong=int(simlo>0 if sign==1 else simhi<0))

def normaldata(path,test):
    with np.load(path) as a:
        d={k:a[k] for k in a}
    labels=d['methods'].tolist()
    n=len(d['index']);m=len(labels)
    assert len(set(labels))==m and (test or m==63) and labels[0]=='full'
    assert len(set(d['index']))==n
    length=d['length']
    assert np.all(length>0) and np.all(d['prefix']>=1)
    first=np.cumsum(length)-length
    scores=d['score'].astype(np.float64)
    assert scores.shape==(m,length.sum(),4) and np.isfinite(scores).all()
    loss,hit,agree,kl=scores.transpose(2,0,1)
    assert np.all((hit==1)|(hit==0)) and np.all((agree==1)|(agree==0))
    assert np.all(agree[0]==1) and np.abs(kl[0]).max()<1.e-6
    assert np.all(agree*(hit!=hit[0])==0)
    assert (loss>=-1.e-6).all() and (kl>=-.0002).all()
    assert not np.any((loss<np.log(2)-1.e-5)&(hit==0))
    correct=np.minimum.reduceat(hit,first,axis=1)
    nll=np.add.reduceat(loss,first,axis=1)
    assert np.array_equal(d['correct'],correct)
    assert np.allclose(nll,d['nll'],atol=2.e-8,rtol=0.)
    d.update(hit=hit[:,first],firstnll=loss[:,first],correct=correct,nll=nll,labels=labels,
        tokens=np.add.reduceat(hit,first,axis=1),agree=np.add.reduceat(agree,first,axis=1),
        kl=np.add.reduceat(kl,first,axis=1))
    if not test:
        if path.stem=='lambada':assert n==5153
        else:
            p=PLAN[path.stem]
            assert n==p['count'] and length.sum()==p['predictions']
            assert (length==1).sum()==p['single'] and d['copy'].sum()==p['seen']
            assert d['prefix'].sum()+length.sum()==p['pieces']
            assert len(np.unique(d['group']))==p['groups']
        if path.stem!='books':assert np.array_equal(np.sort(d['index']),np.arange(n))
    if path.stem=='lambada':
        with np.load('data/nforge/testwords/lambada-0.npz') as prev:
            q=prev['metrics'][np.argsort(prev['index'])][d['index']];known=prev['methods'].tolist()
        pairs=[('full','full'),('raw9','raw-1'),('extrap9','repeat-1'),('raw8','raw-2'),('sum','repeat-2')]
        for here,there in pairs:
            k=labels.index(here);j=known.index(there)
            gap=abs(nll[k]-q[:,j,0]).max()
            mismatch=int((correct[k]!=q[:,j,4]).sum())
            print('previous run',here,gap,mismatch,'/',n)
            assert gap<.01 and mismatch<=1
    return d

def holdout():
    raw=Path('literature/bj-sources.txt').read_text().splitlines()
    omit=json.loads(next(a for a in raw if a.startswith('zero-based excluded indices ')).split('indices ')[1])
    keep=sorted(set(range(4869))-set(omit));assert len(keep)==4818
    dg=hashlib.sha256(''.join(f'{i}\n' for i in keep).encode('ascii')).hexdigest()
    assert dg==raw[-1].split()[-1]=='d888af7071c25009fd6cb33dd114b80f11b0bd3c65c97e4ff16955fa68d3aeb3'
    return np.asarray(keep)

def summary(name,d,mask):
    rows=[]
    for flag,subset in [('all',mask),('single',mask&(d['length']==1)),('multi',mask&(d['length']>1)),
                      ('seen',mask&d['copy']),('unseen',mask&~d['copy']),('upper',mask&d['upper']),
                      ('other',mask&~d['upper'])]:
        if not subset.any():continue
        n=int(subset.sum());t=int(d['length'][subset].sum());g=len(np.unique(d['group'][subset]))
        for j,key in enumerate(d['labels']):
            a=d['correct'][j,subset];b=d['correct'][0,subset]
            rows.append(dict(data=name,part=flag,policy=key,n=n,groups=g,tokens=t,hits=int(a.sum()),
                repairs=int((a>b).sum()),losses=int((a<b).sum()),word=100*a.mean(),first=100*d['hit'][j,subset].mean(),
                token=100*d['tokens'][j,subset].sum()/t,nll=d['nll'][j,subset].sum()/t,
                nll_word=d['nll'][j,subset].mean(),first_nll=d['firstnll'][j,subset].mean(),
                kl=d['kl'][j,subset].sum()/t,agreement=100*d['agree'][j,subset].sum()/t))
    return rows

def compare(name,d,mask,draws):
    labels=d['labels'];lens=d['length'][mask];one=lens==1
    ids=d['group'][mask]
    def delta(k,policy,baseline):
        return d[k][labels.index(policy),mask]-d[k][labels.index(baseline),mask]
    cols=[one,~one,np.ones_like(one),lens]
    for k in ['correct','hit']:
        improvement=delta(k,'extrap9','full')
        cols.extend([improvement*one,improvement*~one])
    controls=[b for b in ['full','extrap9','copy-fast','copy-1','do-early','early-copy','early-stem-copy'] if b in labels]
    for ctrl in controls:
        cols.extend([delta('correct','stem-copy',ctrl),delta('nll','stem-copy',ctrl)])
    out=grouped(ids,np.column_stack(cols),draws,972622).T
    rows=[]
    n=int(mask.sum());g=len(np.unique(ids))
    def add(test,policy,ctrl,metric,sample,sign,tests):
        rows.append(dict(data=name,n=n,groups=g,stage=test,policy=policy,baseline=ctrl,
            metric=metric,**bound(sample,sign,tests)))
    for j,key in [(4,'word'),(6,'first')]:
        u=100*out[j]/out[0];v=100*out[j+1]/out[1]
        for k,r,sign in [('single_pp',u,1),('multi_pp',v,-1),('interaction_pp',u-v,1)]:
            add('mechanism' if j==4 else 'secondary','extrap9','full',key+'_'+k,r,sign,3)
    for i,base in enumerate(controls):
        stage='readout' if i<4 else 'secondary'
        for delta_name,value,sign in [('word_pp',out[8+i*2]*100/out[2],1),('nll',out[9+2*i]/out[3],-1)]:
            add(stage,'stem-copy',base,delta_name,value,sign,8 if i<4 else 6)
    return rows

def intervene(root,test,draws):
    variants={};fields={};metadata=('index','group','distance','control_distance','len_diff','case_diff')
    rows=[];effects=[]
    for case in ['literal','disrupt','placebo']:
        with np.load(root/(case+'.npz')) as file:
            order=np.argsort(file['index'])
            if not variants:
                labels=file['methods'].tolist()
                fields={k:file[k][order] for k in metadata}
            assert labels==file['methods'].tolist()
            for k in metadata:assert np.array_equal(fields[k],file[k][order])
            stats=file['stats'][:,order,:].astype(float)
        assert np.isfinite(stats).all()
        m,n,p=stats.shape;assert p==5 and m==len(labels) and n==len(np.unique(fields['index']))
        atom,alt,single,pair,first=stats.transpose(2,0,1)
        assert (np.minimum(atom,alt)>=-1.e-6).all() and np.all((stats[:,:,2:]==0)|(stats[:,:,2:]==1))
        assert np.all((single+first<=1)&(pair<=first))
        annot=PLAN[case]
        if not test:
            assert n==annot['count'] and len(np.unique(fields['group']))==annot['groups']
            assert (fields['case_diff']==0).sum()==PLAN['checks']['matched_case']
            assert (fields['len_diff']==0).sum()==PLAN['checks']['matched_length']
            assert m==63
        both=-np.logaddexp(-atom,-alt)
        assert np.all(both>=-1.e-6)
        measures={'logodds':alt-atom,'accuracy_pp':100*single,'alternative_pp':100*pair,'first_alt_pp':100*first,
            'either_pp':100*(single+pair),'probability':np.exp(-both),'nll_either':both,'canonical_nll':atom,'alternative_nll':alt}
        for j,policy in enumerate(labels):
            rows.append(dict(case=case,policy=policy,n=n,**{k:v[j].mean() for k,v in measures.items()}))
        variants[case]=measures
    case=fields['case_diff']==0;length=fields['len_diff']==0
    for part,select in [('all',np.ones(n,bool)),('case',case),('length',length),('both',case&length)]:
        if test and part!='all':continue
        group=fields['group'][select];delta=[]
        for k in measures:
            delta.append((variants['disrupt'][k][0]-variants['placebo'][k][0])[select])
        arr=np.column_stack([np.ones(select.sum())]+delta)
        boot=grouped(group,arr,draws,659223).T
        for j,key in enumerate(measures):
            confirm=part=='all' and key in ('logodds','accuracy_pp')
            direction=1 if key in ['alternative_pp','first_alt_pp','canonical_nll'] else -1
            effects.append(dict(part=part,policy='full',n=int(select.sum()),groups=len(np.unique(group)),
                stage='mechanism' if confirm else 'descriptive',metric=key,**bound(boot[1+j]/boot[0],direction,2 if confirm else 1)))
    return rows,effects

def test_sums():
    ids=np.array([11,19,11,57,57]);v=np.array([[1.,4],[2,5],[0,2],[4,2],[1,1]])
    rounded=grouped(ids,v,305,19)
    raw=np.array([[1,6],[2,5],[5,3]])
    choice=np.random.default_rng(19).integers(0,3,size=(305,3))
    assert np.array_equal(rounded[0],raw.sum(0))
    assert np.array_equal(rounded[1:],raw[choice].sum(1))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('data/langpairs/words'))
    parser.add_argument('--test',action='store_true')
    a=parser.parse_args()
    test_sums()
    root=Path('reports/native/wordpath') if a.test else a.root
    dest=Path('cache/bj-audit') if a.test else OUT
    dest.mkdir(exist_ok=True,parents=True)
    reads=[];stats=[];keep=holdout()
    for data in ['lambada'] if a.test else ['lambval','lambada','lambtest','books']:
        d=normaldata(root/(data+'.npz'),a.test)
        all_cases=np.ones(len(d['length']),bool)
        groups=[(data,all_cases)]
        if data=='lambval':
            clean=np.isin(d['index'],keep);assert d['overlap'].sum()==9
            assert np.all(~d['overlap'][clean])
            groups.extend([('val_no_exact',~d['overlap']),('val_strict',clean)])
        for k,filter in groups:
            reads.extend(summary(k,d,filter))
            new=compare(k,d,filter,1000 if a.test else NREP)
            stats.extend(new)
            for x in new:
                print(k,x['stage'],x['policy'],x['baseline'],x['metric'],np.round([x[j] for j in ('delta','simlo','simhi')],6),x['strong'],flush=True)
    interventions,paired=intervene(root/'stress' if a.test else root,a.test,250 if a.test else NREP)
    for line in paired:
        if line['part']=='all':print(line['metric'],[round(line[k],6) for k in ('delta','simlo','simhi')])
    for key,rows in [('readout',reads),('paired',stats),('stress',interventions),('stress-paired',paired)]:
        save(dest/f'bj-{key}.csv',rows)
if __name__=='__main__':main()
