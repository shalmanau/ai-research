"""Reproduce the self-contained hosted CPU validation run from the local source files."""
from pathlib import Path
src='''"""BEIR document and query controls for an independent 256-token replication.
Internet inputs are eight pinned public BEIR files and two public safetensor checkpoints.
Writes only numeric NPZ and audit metadata to the current working directory.
No outbound data, accounts, credentials or remote code are used.
"""
import os,time,tempfile
os.environ['OMP_NUM_THREADS']='4'
os.environ['MKL_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
'''
for f in ['download.py','dataset.py','speed.py','embedding.py']:
 part=Path(f).read_text().split("if __name__=='__main__':")[0]
 part='\n'.join(s for s in part.splitlines() if not s.startswith(('from download import ','from dataset import ','from speed import ')))
 part=part.replace("base=Path('../cache')","base=None").replace('t.set_num_threads(1)','t.set_num_threads(4)')
 src+='\n'+part+'\n'
src+='\nHASHES='+Path('corpus/hashes.json').read_text()+'\n'
src+='''
if __name__=='__main__':
 wall=time.monotonic()
 with tempfile.TemporaryDirectory() as tmp:
  base=Path(tmp)/'weights'
  encode_suite(Path(tmp)/'input',base,Path.cwd(),256,HASHES,True,None)
 print('Completed on',t.get_num_threads(),'CPU threads in',round(time.monotonic()-wall,2),'seconds.',flush=True)
'''
compile(src,'hosted_index.py','exec')
Path('hosted_index.py').write_text(src)
