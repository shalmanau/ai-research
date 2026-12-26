"""Freeze calibration as small numeric arrays, never raw evaluation text."""
from jobs import CORE,package
import base64,hashlib,sys
from pathlib import Path
def make_job(name):
    files=['native/'+s+'.py' for s in (CORE+' basepins family single sparse counter messages codebook traverse rates schedule_fit scheduler_controls switch transmit common_signal slot_confirm').split()]
    files.append('transfer/ring/hstart.py')
    body="""import base64,hashlib
sys.path.insert(0,str(TEMP/'native'))
sys.path.insert(0,str(TEMP/'transfer'/'ring'))
from hstart import sample,digest
from slot_confirm import t,main
(Path('signals')).mkdir(exist_ok=True)
t.set_num_threads(3)
t.set_num_interop_threads(1)
"""
    for short,long in [('switch','switch/noise-8'),('coef','transmit/noise24')]:
        val=Path('reports/native/'+long+'.npz').read_bytes()
        body+=f"x=base64.b64decode({base64.b64encode(val).decode()!r})\nassert hashlib.sha256(x).hexdigest()=={hashlib.sha256(val).hexdigest()!r}\nPath('signals/{short}.npz').write_bytes(x)\n"
    body+="""
if os.getenv('CHECK_ASSEMBLY'):
    from slot_confirm import scale_profile,np
    W=t.tensor(np.load('signals/coef.npz')['weight'])
    A=scale_profile(W,128)
    assert (A[:,:,4:24].mean(2)-W).abs().max()<1.e-6
    print('assembly test',A.shape)
else:
    main(OUT)
"""
    package(files,body,'runs/'+name+'.py')
if __name__=='__main__':make_job(sys.argv[1])
