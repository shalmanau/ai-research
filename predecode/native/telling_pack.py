"""Sample from the full model with a cached path, then evaluate the shorter strategies."""
from pathlib import Path
import base64,zlib,hashlib,sys
from jobs import make
def pack(name):
    body="""import base64,zlib,hashlib
import telling,telling_speed
Path('signals').mkdir(exist_ok=True)
"""
    paths={'noise24.npz':'schedule/8-noise-separate-24.npz','sources.json':'generate/sources.json'}
    for dest,filename in paths.items():
        raw=Path('reports/native/'+filename).read_bytes()
        body+=f"x=zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(raw)).decode()!r}))\nassert hashlib.sha256(x).hexdigest()=={hashlib.sha256(raw).hexdigest()!r}\nPath('signals/{dest}').write_bytes(x)\n"
    body+="""
if os.getenv('CHECK_ASSEMBLY'):
    print('pack OK',flush=True)
    t.set_num_threads(1);telling.unit()
else:
    t.set_num_threads(3)
    dev='cuda:0' if ng else 'cpu'
    telling.run(OUT,dev)
    telling_speed.benchmark(OUT,dev)
"""
    make(name,body,'traverse rates scheduler_controls infer test_cache telling telling_speed')
if __name__=='__main__':pack(sys.argv[1])
