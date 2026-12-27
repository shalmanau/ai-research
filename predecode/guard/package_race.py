"""Self-contained benchmark of a second stochastic target for Kaggle or a local CPU."""
from pathlib import Path
import sys,hashlib
from guard.pack_cb import FILES
def make(job='ckqwen',tag='uq',device='cpu',seconds=11000,n=32):
    originals=Path('runs/cbcheck.py').read_text()
    pre=originals.split('TAGS=')[0]
    post=originals.split('\nfor n,body in modules.items():')[1].split('    import guard.replicate as r')[0]
    files={x:Path(x).read_text() for x in FILES+['guard/race.py','guard/race_live.py']}
    if job.startswith('cl'):
        files['guard/race_sparse.py']=Path('guard/race_sparse.py').read_text()
        files['guard/race_live.py']=files['guard/race_live.py'].replace('from guard.race import compare','from guard.race_sparse import compare')
    files.update({'guard/__init__.py':'','thought/__init__.py':''})
    pre+='modules='+repr(files)+'\nfor n,body in modules.items():'
    nextpart=f"""
    os.environ['CK_DATA']=str(root/'trials')
    from guard.race_live import live
    live(out/'ck-{tag}.json.gz',tag='{tag}',n={int(n)},group=4,limit=96,skip=0,device='{device}',seconds={int(seconds)},threads=2)
"""
    body=pre+post+nextpart
    dest=Path('runs')/(job+'.py')
    compile(body,str(dest),'exec')
    if dest.exists() and dest.read_text()!=body:raise FileExistsError('use a new job name')
    dest.write_text(body)
    print(job,len(body),hashlib.sha256(body.encode()).hexdigest())
if __name__=='__main__':make(*sys.argv[1:])
