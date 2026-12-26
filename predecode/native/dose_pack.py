"""Seal the projected 132-float transmitter and exclude all books used in the length study."""
from jobs import CORE,package
from pathlib import Path
import base64,hashlib,sys,json
def freeze():
    sys.path.insert(0,'transfer/ring')
    from dose_confirm import fresh,digest,Tokenizer,get
    root=Path('reports/native')
    proof=json.load(open(root/'long-data/pg.json'))
    used=sorted(set(r['documents'][0] for r in proof['segments']))
    tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
    u,table=fresh(tok,set(range(100))-set(used))
    src=json.load(open('data/hstart/manifest.json'))['input']
    data={'book':digest(u),'excluded':used,'book_offsets':table}
    for k in ('news','test'):data[k]=src[k+'_extra']['ids_sha']
    (root/'dose/sources.json').write_text(json.dumps(data,indent=2))
    print('training-free control',data['book'],flush=True)
def build(job):
    files=['native/'+s+'.py' for s in (CORE+' basepins family single sparse counter messages codebook traverse rates schedule_fit scheduler_controls switch transmit common_signal dose longtexts dose_confirm').split()]
    files+=['transfer/ring/hstart.py']
    body="""import base64,hashlib
sys.path.insert(0,str(TEMP/'native'))
sys.path.insert(0,str(TEMP/'transfer'/'ring'))
from dose_confirm import t,run,more
Path('signals').mkdir(exist_ok=True)
t.set_num_threads(3)
t.set_num_interop_threads(1)
"""
    for short,long in [('dose.f32','dose/dose.f32'),('coef.npz','transmit/noise24.npz'),('sources.json','dose/sources.json')]:
        val=Path('reports/native/'+long).read_bytes()
        body+=f"x=base64.b64decode({base64.b64encode(val).decode()!r})\nassert hashlib.sha256(x).hexdigest()=={hashlib.sha256(val).hexdigest()!r}\nPath('signals/{short}').write_bytes(x)\n"
    body+="""
if os.getenv('CHECK_ASSEMBLY'):
    print('imports and frozen bytes OK')
    if os.getenv('FULL_CHECK'):
        t.set_num_threads(1);run(OUT,tags=['test'],smoke=True)
else:
    run(OUT,'cuda:0' if t.cuda.is_available() else 'cpu')
"""
    package(files,body,'runs/'+job+'.py')
if __name__=='__main__':
    if not Path('reports/native/dose/sources.json').exists():freeze()
    if len(sys.argv)>1:build(sys.argv[1])
