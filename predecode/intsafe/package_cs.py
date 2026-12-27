from intsafe.package import sources
from pathlib import Path
import sys,hashlib
def main(name='csisolate'):
    packed=sources()
    for module in ('causal','isolate'):packed['intsafe/'+module+'.py']=Path('intsafe/'+module+'.py').read_text()
    for path,s in packed.items():
        if path.endswith('.py'):compile(s,path,'exec')
    head=Path('runs/cfcheck.py').read_text().split('bundle=',1)[0]
    code=head+'bundle='+repr(packed)+'\n'+"""
for name,body in bundle.items():
    p=here/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(body)
    if name.endswith('.py'):compile(body,name,'exec')
def execute(version,file):
    dep=here/('dep-'+version)
    args=[sys.executable,'-m','pip','install','--only-binary=:all:','--no-cache-dir','--no-deps','--quiet','--target',str(dep),
          'onnxruntime=='+version,'onnx==1.20.1','flatbuffers==25.12.19','tokenizers==0.22.2','ml_dtypes==0.5.4']
    subprocess.run(args,cwd=here,check=True)
    env=dict(os.environ,PYTHONPATH=str(here)+os.pathsep+str(dep)+os.pathsep+os.getenv('PYTHONPATH',''))
    subprocess.run([sys.executable,'-B','-u','-m','intsafe.isolate',str(out/file)],cwd=here,env=env,check=True)
if os.getenv('CF_SMOKE'):print('verified',len(bundle))
else:execute('1.24.4','cs-isolated.json.gz')
"""
    compile(code,name,'exec')
    path=Path('runs')/(name+'.py')
    if path.exists() and path.read_text()!=code and ' '+name+' ' in Path('logs/kaggle.txt').read_text():
        raise FileExistsError('immutable launched run')
    path.write_text(code)
    print(path,len(code),hashlib.sha256(code.encode()).hexdigest())
if __name__=='__main__':main(*sys.argv[1:])
