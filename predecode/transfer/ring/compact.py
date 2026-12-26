"""Same byte budget as the six-stage model. The evaluation process only reads a compact table."""
import os
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
import numpy as np
from pathlib import Path
import hashlib,subprocess,sys
store=Path('cache/ring/count');root=Path('results/ring')
def run(*args):
 subprocess.run([str(x) for x in args],check=True)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
raw=store/'train.bin'
assert digest(raw)=='3bd68b6b40ff9f18bd01efed9afe3e97c77c7a46732b8c4beb2bd79cee633fb9'
exe=store/'compact'
run('g++','-std=c++17','-Wall','-O3','ring/compact.cpp','-o',exe)
for tag in sys.argv[1:]:
 gamma,atoms=map(int,tag.split('-'))
 model=store/f'compact-{tag}.model'
 output=store/f'compact-{tag}.bin'
 print('setting',gamma,atoms,flush=True)
 run(exe,'fit',raw,model,gamma,atoms)
 assert model.stat().st_size<=137536*4
 print('sha256',digest(model),'nbytes',model.stat().st_size,flush=True)
 for split in ['dev','test']:
  test=np.load('cache/pg64/'+split+'.npy')
  docs=np.load('cache/pg64/'+split+'docs.npy')
  src=store/(split+'_compact.bin');test.tofile(src)
  print(split,flush=True)
  run(exe,'test',model,src,output)
  y=np.fromfile(output,dtype=np.float32).reshape(len(test),64,2)
  np.savez_compressed(root/'scores'/(f'compact{tag}_173_1000_'+split+'.npz'),metrics=y,docs=docs)
  p=root/'scores'/(f'compact{tag}_173_1000_'+split+'.json')
  import json
  p.write_text(json.dumps({'metrics':{'model':f'compact{tag}_173_1000','train_seed':173,'updates':1000,'params':None,'cpu_s':None,'wall_s':None},
       'setting':tag,'hash':digest(model),'bytes':model.stat().st_size},indent=2))
