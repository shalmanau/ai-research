"""Generate one auditable script for a CPU-only public-data benchmark."""
from pathlib import Path
src='''"""Independent full SciDocs and BIRCO-DORIS-MAE comparison.
All text and checkpoint inputs are public and pinned by SHA256. No upload or
authorization. Work files are ephemeral. Outputs are metrics, top ten internal
document row numbers and integrity metadata only. Uses four CPU threads.
"""
import os,time,tempfile,sys
CPU_WORKERS=4
os.environ['MKL_NUM_THREADS']=os.environ['OMP_NUM_THREADS']=str(CPU_WORKERS)
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
'''
def part(f):
 return Path(f).read_text().split("if __name__=='__main__':")[0]
for f in ('download.py','dataset.py','speed.py','embedding.py','bridge.py','get_stemmer.py','zero.py','compression.py','reserve_score.py','external.py'):
 p=part(f)
 if f=='speed.py':
  p=p.replace("base=Path('../cache')","base=None").replace('t.set_num_threads(1)','t.set_num_threads(CPU_WORKERS)')
  p=p.replace('torch.nn.functional as F','torch.nn.functional as TF').replace('F.','TF.')
 if f=='bridge.py':p=p[p.index('F=np.float32'):p.index('FACTORS=')]+p[p.index('def center('):p.index('def rr(')]
 if f=='reserve_score.py':p=p[p.index('class Context:'):p.index('def lexical(')]
 if f=='zero.py':p=p[:p.index('def signals(')]
 if f=='external.py':
  p=p.replace("EXTERNAL=json.loads(Path('external_input.json').read_text())",'EXTERNAL='+Path('external_input.json').read_text())
 p='\n'.join(line for line in p.splitlines() if not line.startswith(tuple('from '+name+' import ' for name in
             ('dataset','download','speed','embedding','bridge','get_stemmer','zero','compression','reserve_score'))))
 src+='\n'+p+'\n'
src+='''
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as work:
  base=Path(work)/'weights'
  dest=Path(work)/name
  fetch('https://files.pythonhosted.org/packages/py3/s/snowballstemmer/'+name,dest,digest)
  for dataset in ('scidocs','doris'):
   execute_external(dataset,base,Path.cwd(),True)
 note('Complete')
'''
compile(src,'hosted_external.py','exec')
Path('hosted_external.py').write_text(src)
