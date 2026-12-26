"""Build the full-length, no-finetuning experiment with frozen numeric controls."""
from jobs import make
import sys,base64,hashlib,json
from pathlib import Path
def run(job):
    body="""import base64,hashlib,traceback
import tempo_speed,distant
from source import sha
from test_cache import tiny
(Path('signals')).mkdir(exist_ok=True)
"""
    for short,long in [('switch','switch/noise-8'),('coef','transmit/noise24')]:
        val=Path('reports/native/'+long+'.npz').read_bytes()
        body+=f"x=base64.b64decode({base64.b64encode(val).decode()!r})\nassert hashlib.sha256(x).hexdigest()=={hashlib.sha256(val).hexdigest()!r}\nPath('signals/{short}.npz').write_bytes(x)\n"
    signatures={k:json.load(open('reports/native/long-data/'+k+'.json'))['digest'] for k in ('pg','ru')}
    body+=f"known={signatures!r}\n"
    body+="""
if os.getenv('CHECK_ASSEMBLY'):
    t.set_num_threads(1);t.manual_seed(444)
    tempo_speed.profile(tiny(),OUT,True)
    if os.getenv('FULL_CHECK'):
        distant.run(OUT,'ru','cpu',True,known['ru'])
    raise SystemExit(0)
getfiles('llama')
dev='cuda:0' if t.cuda.is_available() else 'cpu'
try:tempo_speed.main(OUT,dev)
except Exception as e:
    traceback.print_exc()
    (OUT/'error-speed.txt').write_text(repr(e))
if ng:t.cuda.empty_cache()
def full(tag,dev):
    try:distant.run(OUT,tag,dev,False,known[tag])
    except Exception as e:
        traceback.print_exc()
        (OUT/f'error-{tag}.txt').write_text(repr(e))
tasks([lambda dev:full('pg',dev),lambda dev:full('ru',dev)])
"""
    more='single sparse counter codebook traverse rates infer test_cache scheduler_controls schedule_fit messages switch transmit common_signal localtime tempo tempo_speed longtexts distant'
    make(job,body,more)
if __name__=='__main__':run(sys.argv[1])
