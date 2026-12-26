"""Bundle the entrypoint. Only public retrieval URLs and local Python source."""
from pathlib import Path
import sys
SPECS={
    'btcurve':('14',[('arc','train',64,32),('gsm','train',0,32)],dict(max_batch=16,caps=tuple(range(0,193,24)))),
    'btpilot':('14',[('arc','train',0,128),('gsm','train',0,128)],dict(max_batch=16)),
    'btreplay':('14',[('arc','train',512,16),('gsm','train',512,16)],dict(max_batch=8)),
    'btfit':('14',[('arc','train',128,384),('gsm','train',128,384)],dict(max_batch=16)),
    'bttest':('14',[('arc','test',0,1172),('gsm','test',0,1319)],dict(max_batch=16)),
    'btlarge':('26',[('arc','train',0,128),('gsm','train',0,128)],dict(max_batch=8)),
}
def pack(job,spec):
    tag,groups,settings=spec
    source={f'thought/{name}.py':Path(f'thought/{name}.py').read_text() for name in ['assets','questions','ouro','trial','runner']}
    source['thought/__init__.py']=''
    if job=='btcurve':
        from thought.curve import precise_grid
        source['thought/trial.py']=precise_grid(source['thought/trial.py'])
    pre="""import os,sys,tempfile
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
"""
    pre+='files='+repr(source)+'\n'
    pre+='''temp=Path(tempfile.mkdtemp(prefix="bt-src-"))
for f,body in files.items():
    p=temp/f
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(body)
sys.path.insert(0,str(temp))
from thought.runner import launch
if __name__=="__main__":
    if os.getenv("CHECK_ASSEMBLY")=="1":
        from thought.test_cache import run
        run()
    else:
'''
    pre+=f'        launch(Path.cwd(),{tag!r},{groups!r},**{settings!r})\n'
    pre=pre.replace("        from thought.test_cache import run\n        run()", "        from thought.ouro import Weights,Store,Decode\n        from thought.trial import runpack\n        m=Weights(fuse=True);print('assembly OK',m.L)")
    compile(pre,job,'exec')
    dest=Path('runs')/(job+'.py')
    if dest.exists() and dest.read_text()!=pre and (' '+job+' ') in Path('logs/kaggle.txt').read_text():
        raise ValueError('Do not overwrite a published package')
    dest.write_text(pre)
    print(job,len(pre))
if __name__=='__main__':
    for job in sys.argv[1:]:pack(job,SPECS[job])
