"""Paired T4 distribution change, with simulation error separated from model fits."""
import argparse
from pathlib import Path
import json
import time
import numpy as np
from experiments.transport.model import (
    NeuralMap, gaussian, additive_loss, static_witness, gaussian_upper, hinge)
from experiments.transport.panel_fit import SEEDS, RAW, DEST, frozen, sha, save
from experiments.transport.pilot import uncertainty

N, SUPP, BLOCK = 16384, 4096, 256
CACHE = Path('local/t4/audit')


def draw_rng(name, seed, role):
    return np.random.default_rng([43003,list(RAW).index(name),seed,role])


def stochastic(student, x, caps, rng):
    """Ordinary stochastic rounding uses the actual bracketing codes before clipping."""
    def quant(v,cap):
        s = cap/student.levels
        a = v/s
        k = np.floor(a)
        return s*np.clip(k+(rng.random(a.shape) < a-k),-student.levels,student.levels)
    z = x
    for t in range(student.steps):
        h = np.tanh(quant(z,caps[t])@student.a+student.bias[t])
        h = np.tanh(quant(h,1.)@student.b+student.b2)
        z = z + (quant(h,1.)@student.c+student.b3)/student.steps
    return z


def block(teacher, student, caps, x, rng, supplement=True):
    """One block, also checking teacher and student anchor consistency."""
    y, jac, _ = teacher.run(x)
    w, wj, _ = student.run(x)
    stat = student.run(x,'nearest',caps,jac=False)[0]
    eps = rng[2].random((student.steps,len(x),student.dim))-.5
    add, dj, over = student.run(x,'additive',caps,eps)
    dither = add.copy()
    if over.any():
        dither[over] = student.run(x[over],'coupled',caps,eps[:,over],False)[0]
    queries = {'stat':stat,'teach':y,'weight':w,'proxy':add}
    if supplement:
        eta = rng[3].normal(size=x.shape)*.01
        queries.update(sr=stochastic(student,x,caps,rng[4]),
                       plus=y+eta,minus=y-eta,post=stat+eta)
        if over.any():
            queries['dither'] = dither
    latent, logjac = teacher.back(np.concatenate(list(queries.values())))
    z = dict(zip(queries,np.split(latent,len(queries))))
    lj = dict(zip(queries,np.split(logjac,len(queries))))
    lp = {k:gaussian(v)-lj[k] for k,v in z.items()}
    wt = additive_loss(x,wj,z['weight'],lj['weight'])
    upper = np.where(over,1.,additive_loss(x,dj,z['proxy'],lj['proxy']))
    lower = static_witness(x,jac,z['stat'],lj['stat'])
    # Equivalent numerical check using the same teacher inverse algorithm
    # to choose a,r at both teacher and static outputs.
    q_t = gaussian(x)-jac
    t = np.exp(q_t-gaussian(z['teach']))
    a = 1.-np.mod(np.exp(-lj['teach']),1.)
    s = np.exp(gaussian(x)-gaussian(z['stat']))
    b = 1.-np.mod(np.exp(-lj['stat']),1.)
    check = hinge(s,b)-hinge(t,a)
    def ms(v):
        return np.mean(v**2,axis=-1)
    data = dict(base_ms=ms(y),stat_mse=ms(stat-y),weight_mse=ms(w-y),
                dither_mse=ms(dither-y),over=over.astype(float),
                logjac=jac,weight_tv=wt,static_lo=lower,dither_hi=upper,
                gap=lower-upper,anchor_absdiff=np.abs(check-lower),
                inverse=np.max(np.abs(z['teach']-x),axis=-1),
                jac_inverse=np.abs(jac-lj['teach']))
    if supplement:
        data.update(sr_mse=ms(queries['sr']-y),post_mse=ms(queries['post']-y),
                    post_upper=gaussian_upper(x,y,stat,jac,lp['plus'],lp['minus']))
        if not over.any():
            lp['dither'] = lp['proxy']
        for k in ('stat','weight','dither','sr','post'):
            data[k+'_log_shift'] = (lp[k]-q_t)/teacher.d
    return data


def prepare(name,seed):
    weights,result = frozen(name,seed)
    full = NeuralMap(weights)
    low = NeuralMap(weights,True)
    rng = [draw_rng(name, seed, i) for i in range(5)]
    caps = full.calibrate(rng[0].normal(size=(4096,full.d)))
    return result,full,low,rng,caps


def pack(values):
    return dict(n=len(values),mean=float(values.mean()),
                se=float(values.std(ddof=1)/np.sqrt(len(values))),
                low=float(values.min()),high=float(values.max()),sha=sha(values))


def study(name,seed):
    start = time.perf_counter()
    cpu = time.process_time()
    fit, t, s, rng, caps = prepare(name,seed)
    rows = []
    for i in range(0,N,BLOCK):
        x = rng[1].normal(size=(BLOCK,t.d))
        rows.append(block(t,s,caps,x,rng,i<SUPP))
        if (i+BLOCK)%4096 == 0:
            print(name,seed,i+BLOCK,'cpu',round(time.process_time()-cpu,1),flush=True)
    data = {k:np.concatenate([r[k] for r in rows if k in r]) for k in rows[0]}
    if not all(np.isfinite(v).all() for v in data.values()):
        raise FloatingPointError('invalid audit values')
    assert len(data['gap'])==N and len(data['sr_mse'])==SUPP
    CACHE.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(CACHE/f'{name}-{seed}.npz',**data,caps=caps)
    audit = {k:pack(v) for k,v in data.items()}
    paired = uncertainty(data['gap'],alpha=.05/24)
    rms = {k:float(np.sqrt(v.mean()/data['base_ms'][:len(v)].mean()))
           for k,v in data.items() if k.endswith('_mse')}
    checks = bool(data['inverse'].max()<1.e-8 and data['jac_inverse'].max()<1.e-8
                  and data['anchor_absdiff'].mean()<1.e-6)
    passes = (paired['bernstein']>=.05 and rms['stat_mse']<.02 and
              rms['dither_mse']<.02 and fit['test']['gain_d']>=.03 and checks)
    result = dict(name=name,seed=seed,dim=t.d,step=fit['step'],rms=rms,
                  test_gain=fit['test']['gain_d'],caps=caps.tolist(),audit=audit,paired=paired,
                  passes=passes,numerical_checks=checks,seconds=time.perf_counter()-start,
                  cpu=time.process_time()-cpu)
    save(DEST/f'{name}-{seed}-audit.json',result)
    print(name,seed,'paired',paired,'pass',passes,'check',checks,flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--tasks',nargs='+',choices=RAW,default=list(RAW))
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    for task in args.tasks:
        for seed in args.seeds:
            file = DEST/f'{task}-{seed}-audit.json'
            if args.resume and file.exists():
                with np.load(CACHE/f'{task}-{seed}.npz') as storage:
                    sums = json.loads(file.read_text())['audit']
                    assert all(sha(storage[k])==v['sha'] for k,v in sums.items())
                continue
            study(task,seed)

