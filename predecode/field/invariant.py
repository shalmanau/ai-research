"""Use the identical unlabelled placement solutions with a rotation-invariant classifier."""
from lab import *
import report
def test(fold,seed=3107):
    predict=predictor(fold,seed,'invariant')
    rows=[]
    for person in GROUPS[fold]:
        raw,y,dates=windows(person,'self')
        for scenario in ('open','hidden','random'):
            p,R=rig(person,scenario)
            x=wire(raw,p,R)
            save={'truth':y.astype('int8'),'changed_p':p,'changed_R':R}
            with np.load(out_dir/f'field-base-{fold}-{seed}-{person}-{scenario}.npz') as prev:
                assert np.array_equal(prev['truth'],save['truth'])
                assert np.array_equal(p,prev['changed_p']) and np.allclose(R,prev['changed_R'])
                cache={}
                for name in sorted(k[:-3] for k in prev.files if k.endswith('_pi')):
                    pi=prev[name+'_pi'];U=prev[name+'_U']
                    v=applymap(x,pi,U)
                    token=hashlib.sha256(v.tobytes()).hexdigest()
                    if token not in cache:cache[token]=predict(v).argmax(1)
                    value=cache[token]
                    save[name+'_pi']=pi;save[name+'_U']=U;save[name+'_y']=value.astype('int8')
                    rows.append(dict(fold=fold,person=person,seed=seed,network='invariant',scenario=scenario,method=name,
                           windows=len(y),sensors=int((p[pi]==IDS).sum()),bn=0,**row_metrics(y,value)))
            np.savez_compressed(out_dir/f'field-invariant-{fold}-{seed}-{person}-{scenario}.npz',**save)
            print(person,scenario,len(cache),flush=True)
    table(f'field_eval_invariant_{fold}_{seed}',rows)
if __name__=='__main__':
    for fold in [1,2]:test(fold)
    report.summarize(report.read(net='invariant'),note='invariant')
