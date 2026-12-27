"""Independent audit of permutation, precise controls, and both one-at-a-time interventions in CP."""
from intsafe.tables import labels,save,read,np,sha,pred,interval
def metrics(z,control):
    assert z.shape==control.shape and np.isfinite(z).all()
    a=pred(z);b=pred(control)
    return dict(n=len(z),different=int((a!=b).sum()),binary=int(((a==1)!=(b==1)).sum()),
                hist=np.bincount(a,minlength=3).tolist(),mse=float(np.mean((z.astype(float)-control)**2)),
                diff_logits=int(np.sum(z!=control)))
def main(folder='data/cpstate'):
    full=[];cal=[];inputs=[];evaluations={}
    for ver in ('old','new'):
        d=read(folder+'/cp-'+ver+'.json.gz')
        assert d['complete']
        r=d['runs'];m=d['metadata'];ids=m['ids'];t=m['calibration']
        assert len(set(ids))==len(ids)==277 and t==36
        y=labels('rte');gold=np.array([y[i] for i in ids])
        inputs.append((ids,m['tokens'],m['input_sha'],m['host']))
        z={k:np.asarray(p['logits'],np.float32) for k,p in r.items()}
        evaluations[ver]=z
        print(m['version'],m['host']['model'])
        assert np.array_equal(z['widen'],z['flag'])
        if ver=='old':
            for field in ('identityflag','perm00flag','perm01flag'):
                assert np.array_equal(z['widen'],z[field])
            assert np.array_equal(z['ordinary'],z['identity'])
        for key in ('protect_one','expose_one'):
            if key not in r:continue
            base=z['widen' if key=='expose_one' else 'ordinary']
            rows=d['calibration'][key]
            assert len(set(u['node'] for u in rows))==len(rows)==len(m['layers'])==38
            for u in rows:
                stats=metrics(np.asarray(u['logits'],np.float32),base[:t])
                assert all(u[f]==v for f,v in stats.items())
                cal.append(dict(trial=key,node=u['node'],layer=m['layers'][str(u['node'])],**stats))
            pick=sorted(rows,key=lambda a:(-a['different'],-a['mse'],a['node']))[0]
            assert pick['node']==r[key]['selected']
            assert metrics(z[key],base[t:])==r[key]['vs_control']
            print(key,pick['node'],m['layers'][str(pick['node'])],pick['different'],'n=',t,'other',sum(bool(u['different']) for u in rows)-1)
        for key in sorted(z):
            v=z[key];u=r[key];offset=t if u['portion']=='test' else 0
            isperm=key.startswith('perm') and not key.endswith('flag')
            if isperm:
                assert len(u['permutations'])==38
                assert u['seed']==5847032+int(key[-2:])
            assert v.shape==(277-offset,3) and np.isfinite(v).all() and sha(v.astype('<f4').tobytes())==u['output_sha']
            a=metrics(v,z['flag'][offset:]);b=metrics(v,z['ordinary'][offset:])
            if 'vs_correct' in u:assert a==u['vs_correct']
            if 'vs_stock' in u:assert b==u['vs_stock']
            ok=((pred(v)==1)==gold[offset:]).astype(int)
            diff=(ok-((pred(z['flag'][offset:])==1)==gold[offset:]).astype(int))*100.
            lo,hi=interval(diff)
            f=dict(version=m['version'],mode=key,permuted=int(isperm),node=u.get('selected',''),n=len(v),
                  contradiction=a['hist'][0],entailment=a['hist'][1],neutral=a['hist'][2],one_class=int(max(a['hist'])==len(v)),
                  diff_flag=a['different'],binary_flag=a['binary'],logits_flag=a['diff_logits'],diff_stock=b['different'],
                  binary_stock=b['binary'],correct=int(ok.sum()),delta_vs_flag=diff.mean(),lo=lo,hi=hi)
            full.append(f)
            print(key,'hist',a['hist'],'different',a['different'],a['binary'],'from stock',b['different'],'correct',ok.sum())
    assert inputs[0]==inputs[1]
    per=[u for u in full if u['permuted']]
    assert len(per)==16
    print('single-class runs',sum(v['one_class'] for v in per),'out of',len(per),'contradiction,entailment,neutral',
          [sum(u[a]==277 for u in per) for a in ('contradiction','entailment','neutral')])
    for key in ('ordinary','flag'):
        print('across versions',key,metrics(evaluations['new'][key],evaluations['old'][key]))
    save('cp-versions',full);save('cp-calibration',cal)
if __name__=='__main__':main()
