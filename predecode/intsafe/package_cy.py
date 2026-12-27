"""Use the two frozen test environments of CP, changing only our test module."""
import sys,hashlib
from pathlib import Path
from intsafe.package import sources
def main(name='cypairs'):
    bundle=sources()
    for filename in ['zero_pairs.py','pairs_run.py','pairs_gold.cpp']:
        path=Path('intsafe')/filename
        bundle[str(path)]=path.read_text()
    for path,s in bundle.items():
        if path.endswith('.py'):compile(s,path,'exec')
    old=Path('runs/cpstate.py').read_text()
    pre=old.split('bundle=',1)[0]+'bundle='+repr(bundle)+'\n'
    rest='for name,body in bundle.items():'+old.split('\nfor name,body in bundle.items():',1)[1]
    code=pre+rest.replace("'intsafe.causal'","'intsafe.pairs_run'").replace('cp-new','cy-new').replace('cp-old','cy-old')
    assert all(t in code for t in ["'intsafe.pairs_run'","'cy-new.json.gz'","'cy-old.json.gz'"])
    compile(code,name,'exec')
    path=Path('runs')/(name+'.py')
    if path.exists() and path.read_text()!=code and ' '+name+' ' in Path('logs/kaggle.txt').read_text():
        raise FileExistsError('immutable launched run')
    path.write_text(code)
    print(path,len(code),hashlib.sha256(code.encode()).hexdigest())
if __name__=='__main__':main(*sys.argv[1:])
