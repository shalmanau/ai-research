"""Frozen AW panel. No texts and no model weights are embedded in the submission."""
from jobs import CORE,package
from pathlib import Path
import base64,hashlib,sys
def pack(name):
    files=['native/'+s+'.py' for s in (CORE+' basepins family single sparse counter messages codebook traverse rates schedule_fit scheduler_controls switch transmit common_signal dose longtexts dose_confirm knob knob_batch knob_model knob_confirm').split()]
    files+=['transfer/ring/hstart.py']
    body="""import base64,hashlib
sys.path.insert(0,str(TEMP/'native'))
sys.path.insert(0,str(TEMP/'transfer'/'ring'))
from knob_confirm import t,run
Path('signals').mkdir(exist_ok=True)
t.set_num_threads(3)
t.set_num_interop_threads(1)
"""
    sources={'dose.f32':'dose/dose.f32','sources.json':'dose/sources.json'}
    for key in ('choice','noise-choice','message-choice'):sources[key+'.json']='knob/'+key+'.json'
    for k,v in sources.items():
        raw=Path('reports/native/'+v).read_bytes()
        body+=f"x=base64.b64decode({base64.b64encode(raw).decode()!r})\nassert hashlib.sha256(x).hexdigest()=={hashlib.sha256(raw).hexdigest()!r}\nPath('signals/{k}').write_bytes(x)\n"
    body+="""
if os.getenv('CHECK_ASSEMBLY'):
    print('imports and frozen bytes OK')
    if os.getenv('FULL_CHECK'):
        t.set_num_threads(1);run(OUT,quick=True)
else:
    run(OUT,'cuda:0' if t.cuda.is_available() else 'cpu')
"""
    package(files,body,'runs/'+name+'.py')
if __name__=='__main__':pack(sys.argv[1])
