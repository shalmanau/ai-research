"""Assemble the explicit larger-model trial and the independent draft-rank extraction."""
from pathlib import Path
import sys,hashlib
from guard.pack_cb import FILES
def make(job):
    originals=Path('runs/cbcheck.py').read_text()
    pre=originals.split('TAGS=')[0]
    post=originals.split('\nfor n,body in modules.items():')[1].split('    import guard.replicate as r')[0]
    more=['guard/'+p+'.py' for p in ('big','rank','rank_assets','crosscheck','data','pack','online')]
    more+=['guard/'+p+'.json' for p in ('cache-dev','cache-bank','source-dev','source-bank')]
    files={x:Path(x).read_text() for x in FILES+more}
    files.update({'guard/__init__.py':'','thought/__init__.py':''})
    pre+='modules='+repr(files)+'\nfor n,body in modules.items():'
    post=post.replace("    compile(body,str(p),'exec')","    if n.endswith('.py'):compile(body,str(p),'exec')")
    nextpart="""
    import gc,traceback
    os.environ['BY_DATA']=str(root/'traces')
    os.chdir(root)
    from guard.big import bigger
    import torch
    info=bigger(out,root)
    try:
        # Distinct output directory. Ranking only. No holdout summary and no policy selection here.
        from guard import data,pack,rank
        torch.backends.cuda.matmul.allow_tf32=False
        gc.collect();torch.cuda.empty_cache()
        for part,count in [('bank',0),('dev',32),('held',192)]:
            data.download(part)
            pack.pack([part])
            if count:
                rank.compute(part,count,'float32','cuda',2,0,str(out),3900)
                for key in ('cache','source'):
                    p=Path('guard')/(key+'-'+part+'.json')
                    (out/('ca-'+p.name)).write_bytes(p.read_bytes())
        info['rank']='ok'
    except Exception as e:
        traceback.print_exc(limit=6)
        info['rank']=type(e).__name__
    print('GPU status',info,flush=True)
    (out/'cb-gpu-status.json').write_text(__import__('json').dumps(info))
"""
    body=pre+post+nextpart
    dest=Path('runs')/(job+'.py')
    compile(body,str(dest),'exec')
    if dest.exists() and dest.read_text()!=body:raise FileExistsError('use a new job name')
    dest.write_text(body)
    print(job,len(body),hashlib.sha256(body.encode()).hexdigest())
if __name__=='__main__':make(sys.argv[1])
