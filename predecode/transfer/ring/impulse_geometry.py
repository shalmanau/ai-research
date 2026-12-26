"""Minimum joint waveform residual when a single address must serve either target."""
from impulse_equivalence import *
@t.inference_mode()
def run():
    verify_choices()
    m=Core('muon')
    h=m.enter(np.random.default_rng(711043).choice(m.vmax,6,replace=False))
    h2=m.enter(np.random.default_rng(711733).choice(m.vmax,24,replace=False))
    a=committed('auto')[0];b=committed('pilot')[0]
    assert (a.j,a.row)==(b.j,b.row)==(0,3051)
    w=m.blocks[0]['up'][a.row].double()
    cap=256.*float(m.blocks[0]['up'].abs().max())
    stats=[];support=[]
    for split,u in (('six',h),('held',h2)):
        bymodel={}
        for label,edit in [('original',None),('auto',a),('pilot',b)]:
            tape,_=matrix(m,u,edit)
            q=Fmat(tape,a);X=F.normalize(q,dim=0)
            x=X[:,a.col];y=X[:,b.col]
            corr=float(x@y);lower=(1.-abs(corr))/2.
            bisector=F.normalize(x+np.sign(corr)*y,dim=0)
            check=1.-float(t.minimum((bisector@x).square(),(bisector@y).square()))
            assert abs(check-lower)<1.e-10
            a1=ls(q,a,w);a2=ls(q,b,w)
            keep=t.ones(len(w),dtype=t.bool);keep[a.col]=False;keep[b.col]=False
            worst=t.maximum(a1[3],a2[3])
            assert float(worst.min())>=lower-1.e-9
            aok=keep&(a1[0]!=w)&((a1[0]-w).abs()<=cap)&(a1[2]<=.02)
            bok=keep&(a2[0]!=w)&((a2[0]-w).abs()<=cap)&(a2[2]<=.02)
            if lower>.02:assert int((aok&bok).sum())==0
            stats.append(dict(split=split,trajectory=label,rho=corr,lower=lower,ideal_reached=check,
                              best_column=float(worst[keep].min()),n_auto=int(aok.sum()),n_pilot=int(bok.sum()),
                              intersection=int((aok&bok).sum())))
            bymodel[label]=(aok,bok)
        joint=bymodel['auto'][0]&bymodel['pilot'][1]
        if split=='six':
            for index,tag in enumerate(('auto','pilot')):
                with (EQUIV/tag/'columns.csv').open() as f:raw=list(csv.DictReader(f))
                ref=t.tensor([int(z['eligible']) and float(z['actual'])<=.02 for z in raw],dtype=t.bool)
                assert t.equal(ref,bymodel[tag][index])
        support.append(dict(split=split,auto=int(bymodel['auto'][0].sum()),pilot=int(bymodel['pilot'][1].sum()),
                            same_column=int(joint.sum())))
        for row in stats[-3:]:print(row,flush=True)
        print(support[-1],flush=True)
    write(stats,EQUIV/'angles.csv');write(support,EQUIV/'overlap.csv')
if __name__=='__main__':run()

