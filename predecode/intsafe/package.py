"""Assemble the private, reproducible cross-processor test without shipping weights or inputs."""
import os,hashlib,sys
from pathlib import Path
def sources():
    text=Path('factcheck/cpu_probe.py').read_text()
    helper=text.split('PROJECTION = {')[0]+'SCRIPT = '+text.split('SCRIPT = ',1)[1].split('def open_session',1)[0]
    table={'factcheck/__init__.py':'','factcheck/cpu_probe.py':helper,'intsafe/__init__.py':''}
    for base in ('matching.cpp','packing.py','rewrite.py','transfer.py'):
        p=Path('intsafe')/base;table[str(p)]=p.read_text()
    return table
def package(job='cfcheck'):
    pack=sources()
    for name,src in pack.items():
        if name.endswith('.py'):compile(src,name,'exec')
    pre='''from pathlib import Path
import os,sys,subprocess,tempfile
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false")
out=Path.cwd()
here=Path(tempfile.mkdtemp(prefix="safe16-"))
'''
    pre+='bundle='+repr(pack)+'\n'
    pre+='''for name,body in bundle.items():
    p=here/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(body)
    if name.endswith('.py'):compile(body,name,'exec')
if os.getenv('CF_SMOKE'):
    print('verified',len(bundle))
else:
    dep=here/'dep'
    args=[sys.executable,'-m','pip','install','--only-binary=:all:','--no-cache-dir','--no-deps','--quiet','--target',str(dep),
          'onnxruntime==1.24.4','onnx==1.20.1','flatbuffers==25.12.19','tokenizers==0.22.2','ml_dtypes==0.5.4']
    subprocess.run(args,cwd=here,check=True)
    env=dict(os.environ,PYTHONPATH=str(here)+os.pathsep+str(dep)+os.pathsep+os.getenv('PYTHONPATH',''))
    subprocess.run([sys.executable,'-B','-u','-m','intsafe.transfer',str(out/'cfcheck.json.gz'),'4'],cwd=here,env=env,check=True)
'''
    dst=Path('runs')/(job+'.py')
    compile(pre,job,'exec')
    if dst.exists() and dst.read_text()!=pre and (' '+job+' ') in Path('logs/kaggle.txt').read_text():raise FileExistsError('immutable launched run')
    dst.write_text(pre);print(job,len(pre),hashlib.sha256(pre.encode()).hexdigest())
if __name__=='__main__':package(*sys.argv[1:])
