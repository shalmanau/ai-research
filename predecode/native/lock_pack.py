"""Seal the three split IDs for the controlled message intervention."""
from jobs import CORE,package
from pathlib import Path
import base64,hashlib,sys,json
ROOT=Path('reports/native/lock')
def setup():
    sys.path.insert(0,'transfer/ring')
    from lock_panel import books,digest,Tokenizer,get
    root=Path('reports/native')
    prev=json.load(open(root/'dose/sources.json'))
    used=sorted(set(prev['excluded'])|set(i for i,k in prev['book_offsets']))
    tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
    u,table=books(tok,used)
    data={'book':digest(u),'excluded':used,'book_offsets':table,'test':prev['test'],'news':prev['news']}
    ROOT.mkdir(exist_ok=True,parents=True)
    (ROOT/'setup.json').write_text(json.dumps(data,indent=2))
    print('books',data['book'],flush=True)
def build(job):
    files=['native/'+s+'.py' for s in (CORE+' basepins family localtime longtexts lockstep lock_panel').split()]
    files+=['transfer/ring/hstart.py']
    body="""import base64,hashlib
sys.path.insert(0,str(TEMP/'native'))
sys.path.insert(0,str(TEMP/'transfer'/'ring'))
from lock_panel import t,run
Path('signals').mkdir(exist_ok=True)
t.set_num_threads(3)
t.set_num_interop_threads(1)
"""
    for short,long in [('dose.f32','dose/dose.f32'),('setup.json','lock/setup.json')]:
        val=Path('reports/native/'+long).read_bytes()
        body+=f"x=base64.b64decode({base64.b64encode(val).decode()!r})\nassert hashlib.sha256(x).hexdigest()=={hashlib.sha256(val).hexdigest()!r}\nPath('signals/{short}').write_bytes(x)\n"
    body+="""
if os.getenv('CHECK_ASSEMBLY'):
    print('imports and frozen bytes OK')
    if os.getenv('FULL_CHECK'):
        t.set_num_threads(1);run(OUT,quick=True)
else:
    run(OUT,'cuda:0' if t.cuda.is_available() else 'cpu')
"""
    package(files,body,'runs/'+job+'.py')
if __name__=='__main__':
    if not (ROOT/'setup.json').exists():setup()
    if len(sys.argv)>1:build(sys.argv[1])
