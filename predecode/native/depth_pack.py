"""Package the frozen synthetic-only fit and document-level evaluation of BD."""
from jobs import make
from pathlib import Path
import base64,hashlib,sys
def pack(name):
    proof=Path('reports/native/knob-depth/new.json').read_bytes()
    body=f"""import base64,hashlib
import knob_depth
Path('signals').mkdir(exist_ok=True)
b=base64.b64decode({base64.b64encode(proof).decode()!r})
assert hashlib.sha256(b).hexdigest()=={hashlib.sha256(proof).hexdigest()!r}
Path('signals/new.json').write_bytes(b)
if os.getenv('CHECK_ASSEMBLY'):
    print('pack OK',flush=True)
    t.set_num_threads(1)
    if os.getenv('FULL_CHECK'):knob_depth.run(OUT,'cpu',quick=True)
else:
    t.set_num_threads(3)
    knob_depth.run(OUT,'cuda:0' if ng else 'cpu')
"""
    make(name,body,'single knob knob_batch knob_model knob_curve knob_docs knob_depth')
if __name__=='__main__':pack(sys.argv[1])
