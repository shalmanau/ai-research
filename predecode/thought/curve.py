"""BW: densify the observational grid without altering the frozen BT implementation."""
from pathlib import Path
def precise_grid(source):
    assert source.count('cap==caps[0]')==3
    source=source.replace('cap==caps[0]','cap==48')
    assert source.count('codes=t.stack(tokens,dim=1).cpu().numpy()')==1
    return source.replace('codes=t.stack(tokens,dim=1).cpu().numpy()',
                          'codes=t.stack(tokens,dim=1).cpu().numpy() if tokens else np.empty((s.B,0),dtype="<i4")')
def verify():
    from thought import trial as T
    from types import ModuleType
    import hashlib
    v=ModuleType('v3curve')
    exec(compile(precise_grid(Path('thought/trial.py').read_text()),'curve_trial.py','exec'),v.__dict__)
    class Tiny:
        suffix=[4,5,6];neutral=[6,7,8];challenge=[12,13,14]
        abc=list(range(50,55));digits=list(range(50,61))
        def number(self,ids):return str(ids[0]),len(ids),1
    for task in ('arc','gsm'):
        def trial(pack,caps):
            m=T.Weights(None)
            s=T.Store(m,3,242)
            return pack(s,T.Decode(s),Tiny(),[[1,8,2,7],[1,3],[1,2,4,7,3,5]],['ABCD']*3,task,caps=caps,verify=True,record=True)[0]
        a=trial(T.runpack,(48,120,192))
        b=trial(v.runpack,tuple(range(0,193,24)))
        for x,y in zip(a,b):
            assert y['0']['used']==0 and y['0']['path']==hashlib.sha256(b'').hexdigest()
            for cap in x:assert x[cap]==y[cap],(cap,task)
            assert all(('shift' in z['branches'])==(c=='48') for c,z in y.items())
        print(task,'denser grid retains exact original paths, answers and diagnostic reads')
if __name__=='__main__':verify()
