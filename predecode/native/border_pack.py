"""Frozen document IDs and trajectories of the initial repeated sequence."""
from jobs import make
from pathlib import Path
import zlib,base64,hashlib,sys
def pack(name):
    proof=Path('reports/native/marker/border.json').read_bytes()
    body=f"""import base64,zlib,hashlib
import border
Path('signals').mkdir(exist_ok=True)
b=zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(proof,9)).decode()!r}))
assert hashlib.sha256(b).hexdigest()=={hashlib.sha256(proof).hexdigest()!r}
Path('signals/border.json').write_bytes(b)
if os.getenv('CHECK_ASSEMBLY'):
    print('pack OK',flush=True)
else:
    t.set_num_threads(3)
    border.run(OUT,'cuda:0' if ng else 'cpu')
"""
    make(name,body,'single knob knob_batch knob_model knob_curve external border')
if __name__=='__main__':pack(sys.argv[1])
