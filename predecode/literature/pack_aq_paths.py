"""Bundle the fixed AQ path test for a clean CPU/GPU machine, no local data or weights included.
Usage: from project root, python literature/pack_aq_paths.py /path/to/fresh_aq_job.py
"""
from pathlib import Path
import os,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
from cortex.pack import package
PROGRAM=r'''
sys.path.insert(0,str(TEMP/'literature'))
import check_aq_paths as ap
import summarize_aq_paths as stats
from source import sha,get
from pathlib import Path
import json,os,sys,hashlib,time
from llama import Llama
import torch as t
t.set_num_threads(1)
t.backends.cuda.matmul.allow_tf32=False
t.manual_seed(2224)
ap.audit(ap.tiny())
if '--check' in sys.argv:
    print('AQ assembly verified',flush=True)
    raise SystemExit(0)
if '--run' not in sys.argv and not (OUT==Path('/kaggle/working')):
    raise SystemExit('Specify --run to fetch the public model weights and run the measurements.')
t.set_num_threads(3)
dev='cuda:0' if t.cuda.is_available() else 'cpu'
OUT=OUT/'aq_paths'
OUT.mkdir()
stats.HERE=ap.OUT=OUT
metadata=__FROZEN__
f=TEMP/'reports'/'native'/'long-data'/'pg.json'
f.parent.mkdir(exist_ok=True,parents=True)
f.write_text(json.dumps(metadata))
hashes={'model.safetensors':'17078184f88fd28200b3e2dc226f23d4dbdc60aa91aa4504728e519e77fc97e0',
        'config.json':'2c7ec16e010797ec48f877eb8401a06579d7810954f6c5dcd0624b1471073f66',
        'tokenizer.json':'6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b'}
for k in hashes:
    assert sha(get('llama',k))==hashes[k]
m=Llama(dev)
ap.audit(m,True)
manifest=dict(torch=str(t.__version__),device=dev,hardware=t.cuda.get_device_name(dev) if dev!='cpu' else 'cpu',
             hashes=hashes,pg=metadata['digest'],tf32=False)
(OUT/'environment.json').write_text(json.dumps(manifest,indent=2))
for tag in ('pg','validation'):
    ap.run(m,tag)
    stats.analyse(tag)
    sums={p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='sums.json'}
    (OUT/'sums.json').write_text(json.dumps(sums,indent=2))
'''
mods='source texts stories llama short panel traverse rates test_cache infer scheduler_controls longtexts localtime'.split()
files=['native/'+p+'.py' for p in mods]+['literature/check_aq_paths.py','literature/summarize_aq_paths.py']
if __name__=='__main__':
    data=json.loads(Path('reports/native/long-data/pg.json').read_text())
    package(files,PROGRAM.replace('__FROZEN__',repr(data)),sys.argv[1])
