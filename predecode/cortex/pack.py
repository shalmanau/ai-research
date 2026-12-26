"""Build a standalone Kaggle Python job from allow-listed source files."""
from pathlib import Path
import sys,ast
files=['runs/english.py','runs/ring.py']+['geometry/'+p+'.py' for p in ['correspond','blocks','frames','readjust']]+['cortex/'+p+'.py' for p in ['export','match','adapter','performance','batch']]
def package(files,body,dest):
    files={p:Path(p).read_text() for p in files}
    assert not Path(dest).exists()
    for path in files:assert path.endswith('.py') and not Path(path).is_absolute() and '..' not in path
    code="""import os,sys,tempfile
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
SOURCES="""+repr(files)+"""
OUT=Path.cwd()
TEMP=Path(tempfile.mkdtemp())
os.chdir(TEMP)
for d in ['cache','cortex','geometry','runs','results','reports']:
    Path(d).mkdir(exist_ok=True)
for path,src in SOURCES.items():
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(src)
Path('runs/__init__.py').touch()
sys.path[:0]=[str(TEMP/d) for d in ['cortex','geometry','.']]
"""+body+'\n'
    ast.parse(code)
    Path(dest).write_text(code)
if __name__=='__main__':
    dst,tag=sys.argv[1:3]
    teacher=sys.argv[3] if len(sys.argv)>3 else None
    package(files,f'from batch import job\njob({tag!r},OUT,teacher={teacher!r})','runs/'+dst+'.py')
