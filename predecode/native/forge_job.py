"""Standalone private run. Frozen external benchmark plus the independent development set of schedules."""
from jobs import make
import hashlib,base64,sys
from pathlib import Path
src=Path('reports/native/schedule/8-noise-separate-24.npz')
data=src.read_bytes()
digest='78131d16769d4617000aa51384e0cff37cfcba7ed0260c35dedae269f2b1a1c2'
assert hashlib.sha256(data).hexdigest()==digest
if __name__=='__main__':
    body=f"""import time,traceback,hashlib,base64
import primary
import distill
from texts import data
start=time.monotonic()
payload=base64.b64decode({base64.b64encode(data).decode()!r})
assert hashlib.sha256(payload).hexdigest()=={digest!r}
(OUT/'fixed').mkdir(exist_ok=True)
(OUT/'fixed'/'noise24.npz').write_bytes(payload)
if os.getenv('CHECK_ASSEMBLY'):
    from test_primary import test
    test()
    raise SystemExit(0)
try:
    primary.full_study(OUT)
except Exception as e:
    traceback.print_exc()
    (OUT/'primary-error.txt').write_text(repr(e))
getfiles('llama')
for k in ('validation','train'):data(k)
def sweep(names,device):
    for name in names:
        if time.monotonic()-start>9*3600:
            print('remaining runtime reserved for archiving',device,name,flush=True)
            return
        distill.stage(OUT,name,device)
tasks([lambda d:sweep(['llama','1_2x9_1','0_1x19_1'],d),lambda d:sweep(['lee','2_2x9_0','4x5','1_1x19_0'],d)])
print('closed',round(time.monotonic()-start,1),flush=True)
"""
    more='vgrid single sparse counter topcells traverse dilation policies basepins family yfirst lee ytext external items assess batchgpu '
    more+='rates schedule_fit scheduler_controls infer test_cache speed distill temp_control primary test_primary'
    make(sys.argv[1],body,more)
