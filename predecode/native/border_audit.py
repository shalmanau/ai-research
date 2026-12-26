"""Audit the structural distinction between first address and maximal monochrome prefix."""
from pathlib import Path
import numpy as np,csv,json,sys
def save(root,name,rows):
    with open(root/('bf-'+name+'.csv'),'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def rate(a):return float(np.mean(a))*100.
def sample(tag,group,z,repeat,width,target,stage):
    assert z.shape[1:]==(32,2)
    g,r=z.transpose(2,0,1)
    left=np.arange(32)[None,:]<width[:,None]
    right=~left
    assert np.array_equal(width,np.cumprod(repeat.astype('int64'),1).sum(1))
    first=left.copy();first[:,1:]=False
    src=np.min(np.where(left,r,np.inf),1)
    rest=np.max(np.where(right,r,0.),1)
    mark=(g>0.)
    positive=np.min(np.where(left,g,np.inf),1)
    negative=np.max(np.where(right,g,-np.inf),1)
    recall=rate(mark[left]);spec=rate(~mark[right])
    big=(src>1000*rest)&(src>0.)
    copies=repeat&right
    blank=''
    row=dict(domain=tag,condition=group,weight=target,step=stage,num=len(r),prefix_count=int(left.sum()),outside_count=int(right.sum()),
       all_interior_count=int(copies.sum()),invisible=int(np.sum(width==32)),recall=recall,specificity=spec,
       positive_first=rate(mark[:,0]),positive_after_run=rate(mark[np.arange(len(g))[width<32],width[width<32]]) if (width<32).any() else blank,
       mark12=rate(mark[:,12]),positive_copy=rate(mark[copies]) if copies.any() else blank,
       wrong_first=int(np.sum(mark!=first)),wrong_run=int(np.sum(mark!=left)),wrong_id=int(np.sum(mark!=repeat)),
       whole_correct=rate(np.all(mark==left,1)),factor_1k=rate(big),positive_min=positive.min(),negative_max=negative.max(),
       n_both=int(((positive<=0)&(negative>0)).sum()),left_p50=np.median(src),right_p50=np.median(rest),
       left_min=src.min(),right_max=rest.max(),fp=int(mark[right].sum()),fn=int((~mark&left).sum()),
       dev_g=np.max(np.where(left,np.abs(g-g[:,:1]),0.)),dev_r=np.max(np.where(left,np.abs(r-r[:,:1]),0.)),
       pass_joint=int(recall>=99 and spec>=99.9))
    return row
def audit(folder=Path('data/border'),dest=Path('results'),quick=False):
    meta=json.load(open(folder/'sources.json'))
    tags=['train'] if quick else ['train','news','storytest','lambada','noise']
    if not quick:assert meta==json.load(open('reports/native/marker/border.json'))
    doc=[];snaps=[];review=[];cause=[];contrast=[];check=[]
    steps=[2,3,5,7,8]
    for j,tag in enumerate(tags):
        print('check',tag,flush=True)
        for group in ([''] if tag=='noise' else ['','-changes']):
            with np.load(folder/(tag+group+'.npz')) as z:
                assert list(z['stages'])==steps
                a=z['profiles'].astype('d')
                eq=np.unpackbits(z['repeat'],axis=-1).astype('bool')
                width=z['width']
                assert np.isfinite(a).all() and (a[...,1]>=0).all()
                if not group:
                    assert a.shape==(4 if quick else 1024,2,5,32,2)
                    assert (width>=1).all()
                    samples={'all':(a,eq,width)}
                    if tag!='noise':
                        samples['start']=(a[:len(a)//2],eq[:len(a)//2],width[:len(a)//2])
                        samples['inside']=(a[len(a)//2:],eq[len(a)//2:],width[len(a)//2:])
                else:
                    n=2 if quick else 32
                    assert a.shape==(6,n,2,5,32,2)
                    conditions=z['conditions'].tolist()
                    assert conditions==['one','two','four','eight','break4','break8']
                    assert np.all(width==np.array([1,2,4,8,1,1])[:,None]) and eq[...,12].all()
                    samples={cond:(a[i],eq[i],width[i]) for i,cond in enumerate(conditions)}
                    methods=z['methods'].tolist();s=z['stats'].astype('d')
                    assert methods==['raw','full_edit','zero','initial','rest','copy','teacher']
                    assert s.shape==(6,n,len(methods),15,6) and np.isfinite(s).all()
                    assert np.isin(s[...,:3],[0,1]).all() and s[...,3:].min()>-2.e-5
                    assert np.abs(s[:,:,1,:,4]).max()<2.e-5 and np.abs(s[:,:,-1,:,5]).max()<2.e-5
                    assert np.array_equal(s[[0,4,5],:,2],s[[0,4,5],:,3])
                    for c,name in enumerate(conditions):
                        v=s[c].mean(2)
                        W=np.random.default_rng(43392+j*6+c).multinomial(n,[1/n]*n,150 if quick else 20000)/n
                        for i,m in enumerate(methods):
                            r=v[:,i].mean(0)
                            def summarize(u):
                                return np.quantile(u,[.025,.975])
                            denominator=v[:,0,4]
                            goal=W@denominator
                            assert goal.min()>1.e-6
                            lo,hi=summarize(1-(W@v[:,i,4])/goal)
                            x=dict(source=tag,case=name,arm=m,lines=n,positions=n*15,
                                   agree_full=r[0]*100,agree_teacher=r[1]*100,accuracy=r[2]*100,
                                   nll=r[3],kl_full=r[4],kl_teacher=r[5],share=1-r[4]/denominator.mean(),low=lo,high=hi)
                            cause.append(x)
                        diff=v[:,2,4]-v[:,3,4];lo,hi=summarize((W@diff)/goal)
                        x,y=cause[-len(methods)+2],cause[-len(methods)+3]
                        contrast.append(dict(source=tag,case=name,n=n,single=x['share'],prefix=y['share'],
                            difference=diff.mean()/denominator.mean(),dlow=lo,dhigh=hi,
                            passed=int(x['share']<.7 and y['share']>=.9),wins=int((diff>0).sum())))
            for label,(profiles,copies,run) in samples.items():
                for m,w in enumerate((.49609375,-24.)):
                    for l,k in enumerate(steps):
                        evalrow=sample(tag,label,profiles[:,m,l],copies,run,w,k)
                        doc.append(evalrow)
                        if k==3 and label=='all':
                            snaps.append(evalrow)
                            for ix in range(len(profiles)):
                                u=profiles[ix,m,l]
                                pred=u[:,0]>0
                                left=np.arange(32)<run[ix]
                                if np.any(pred!=left) or u[left,1].min()<1000*u[~left,1].max(initial=0):
                                    review.append(dict(domain=tag,which=ix,weight=w,prefix=run[ix],first_gate=u[0,0],
                                           worst_after=u[~left,0].max(initial=-999),flags=''.join('1' if ok else '0' for ok in pred),
                                           repeats=''.join('1' if ok else '0' for ok in copies[ix])))
        last=snaps[-2]
        print('position',tag,*[round(float(last[key]),5) for key in ('positive_first','recall','specificity','factor_1k','whole_correct')],flush=True)
    for label in ('four','eight'):
        rows=[a for a in contrast if a['case']==label]
        print('causal',label,[(a['source'],round(a['single'],4),round(a['prefix'],4)) for a in rows])
    print('outside copies at position 12',max(r['mark12'] for r in doc if r['condition'] in ('four','eight','break4','break8') and r['step']==3 and r['weight']>0))
    for k,data in [('profile',doc),('primary',snaps),('outliers',review),('causal',cause),('contrast',contrast)]:
        if data:save(dest,k,data)
if __name__=='__main__':audit(Path('reports/native/border-smoke'),Path('reports/native/border-smoke'),True) if 'smoke' in sys.argv else audit()
