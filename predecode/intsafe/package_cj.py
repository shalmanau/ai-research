"""Assemble the same pinned runtime as CF. The only files sent are these source files."""
import sys,hashlib
from pathlib import Path
from intsafe.package import sources
def code(extra,run,job):
    pack=sources()
    for path in extra:pack[path]=Path(path).read_text()
    for name,b in pack.items():
        if name.endswith('.py'):compile(b,name,'exec')
    old=Path('runs/cfcheck.py').read_text()
    pre=old.split('bundle=',1)[0]+'bundle='+repr(pack)+'\nfor name,body in bundle.items():'+old.split('\nfor name,body in bundle.items():',1)[1]
    pre=pre.replace("'intsafe.transfer',str(out/'cfcheck.json.gz'),'4'",run)
    assert run in pre
    dst=Path('runs')/(job+'.py')
    compile(pre,job,'exec')
    if dst.exists() and dst.read_text()!=pre and (' '+job+' ') in Path('logs/kaggle.txt').read_text():raise FileExistsError('immutable launched run')
    dst.write_text(pre);print(job,len(pre),hashlib.sha256(pre.encode()).hexdigest())
def core():
    return ['intsafe/'+f for f in ('pairflip.cpp','avx2.cpp','shift_fast.cpp','ort16.cpp','fused.py','accelerator.py','test_packing.py','runner.py')]
def package(job='cfkernel'):
    files=core()+['factcheck/multi_worker_template.py','factcheck/multi_files.json','intsafe/micro.py','intsafe/combined.py']
    code(files,"'intsafe.combined',str(out)",job)
if __name__=='__main__':package(*sys.argv[1:])
