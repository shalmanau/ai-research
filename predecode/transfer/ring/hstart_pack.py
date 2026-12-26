"""Run from bridge/. All input hashes can be reproduced via the generated job."""
import sys,os,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[2]
os.chdir(root);sys.path.insert(0,str(root))
from cortex.pack import package
dst=Path(sys.argv[1]) if len(sys.argv)>1 else Path('runs/hstart.py')
files=['native/'+p+'.py' for p in 'source texts stories llama short panel basepins family'.split()]
files.append('transfer/ring/hstart.py')
package(files,"""sys.path[:0]=[str(TEMP/'native'),str(TEMP/'transfer'/'ring')]
from hstart import run
run(OUT,threads=3)
""",dst)
for p in files+[dst]:print(hashlib.sha256(Path(p).read_bytes()).hexdigest(),p)
