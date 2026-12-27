"""Run blinded numerical replication before the T2 intervention."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from experiments.transport.model import (PILOT, checkpoint, NeuralMap, audit_draws)
from experiments.transport.test_model import centered_jacobian


def prepare(root,name):
    w,digest=checkpoint(root,name)
    teacher=NeuralMap(w)
    student=NeuralMap(w,quant_weights=True)
    caps=teacher.calibrate(np.random.default_rng(8192).normal(size=(4096,teacher.d)))
    return teacher,student,caps,digest


def validation(root,name):
    start=time.process_time()
    teacher,student,caps,digest=prepare(root,name)
    x=np.random.default_rng(8193).normal(size=(512,teacher.d))
    independent=audit_draws(teacher,student,caps,x)
    keys={'base':'base_ms','w8_mse':'w8_mse','static_mse':'a8_mse',
          'static_lo':'w8a8_lower','weight_tv':'weight_tv','jac':'logj'}
    dev={}
    with np.load(root/f'{name}-8191-audit-draws.npz',allow_pickle=False) as archive:
        for i,k in keys.items():
            dev[i]=float(abs(independent[i]-archive[k][:len(x)]).max())
            np.testing.assert_allclose(independent[i],archive[k][:len(x)],atol=2.e-8,rtol=1.e-8)
    y,ld,_=teacher.run(x)
    back,lj=teacher.back(y)
    err=float(abs(back-x).max())
    err_j=float(abs(ld-lj).max())
    if max(err,err_j)>2.e-10:raise ArithmeticError('round trip')
    noise=np.random.default_rng(3482).random((student.steps,8,student.dim))-.5
    # Match the default unit caps in centered_jacobian.
    actual=student.run(x[:8],'additive',noise=noise)[1]
    numeric=np.linalg.slogdet(centered_jacobian(student,x[:8],noise))[1]
    bound=float(abs(actual-numeric).max())
    if bound>2.e-7:raise ArithmeticError('finite difference')
    return dict(model=name,digest=digest,n=len(x),max_deviation=dev,roundtrip=err,
                jac_roundtrip=err_j,jac_finite_difference=bound,
                rho_teacher=teacher.rho,rho_weight=student.rho,
                cpu_seconds=time.process_time()-start)


def uncertainty(gap,alpha=.05/3):
    n=len(gap)
    if n<2 or np.any((gap < -2)|(gap>1)):
        raise ValueError('invalid observations for concentration')
    variance=gap.var(ddof=1)
    emp=np.sqrt(2*variance*np.log(2/alpha)/n)+7*3*np.log(2/alpha)/(3*(n-1))
    hoe=3*np.sqrt(np.log(1/alpha)/(2*n))
    return dict(bernstein=float(gap.mean()-emp),hoeffding=float(gap.mean()-hoe),
                mean=float(gap.mean()),se=float(np.sqrt(variance/n)))


def test(root,cache,name,n=16384):
    start=time.process_time()
    teacher,student,caps,digest=prepare(root,name)
    latent=np.random.default_rng(19733)
    noise=np.random.default_rng(19734)
    smooth=np.random.default_rng(19735)
    traces=[]
    for i in range(0,n,256):
        x=latent.normal(size=(min(256,n-i),teacher.d))
        out=audit_draws(teacher,student,caps,x,noise,smooth)
        traces.append(out)
        if (i+len(x)) % 4096==0:
            print(name,i+len(x),'draws',round(time.process_time()-start,1),'CPU seconds',flush=True)
    vals={k:np.concatenate([z[k] for z in traces]) for k in traces[0]}
    np.savez_compressed(cache/(name+'_draws.npz'),**vals,caps=caps)
    stat=uncertainty(vals['gap'])
    rmse={k:float(np.sqrt(v.mean()/vals['base'].mean())) for k,v in vals.items()
          if k.endswith('_mse')}
    metrics={k:dict(mean=float(v.mean()),se=float(v.std(ddof=1)/np.sqrt(n)))
             for k,v in vals.items()}
    return dict(model=name,digest=digest,n=n,metrics=metrics,paired_gap=stat,
                overload=int(vals['over'].sum()),normalized_rmse=rmse,
                passed=bool(stat['bernstein']>=.05 and rmse['dither_mse']<.02),
                cpu_seconds=time.process_time()-start)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--root',required=True,type=Path)
    a.add_argument('--cache',type=Path,default=Path('local/t2'))
    a.add_argument('--dest',type=Path,default=Path(__file__).parent/'results')
    a.add_argument('--mode',choices=['check','pilot'],required=True)
    args=a.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    args.cache.mkdir(exist_ok=True,parents=True)
    results=[]
    for model in PILOT:
        if args.mode=='check':
            result=validation(args.root,model)
        else:
            assert (args.dest/(model+'_check.json')).exists()
            result=test(args.root,args.cache,model)
        print(result,flush=True)
        results.append(result)
        (args.dest/(model+'_'+args.mode+'.json')).write_text(json.dumps(result,indent=2))
    if args.mode=='pilot':
        print('Promote',sum(x['passed'] for x in results)>=2 and
              all(x['paired_gap']['mean']>0 for x in results))

