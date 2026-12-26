"""Build the prepared segment-depth study from tracked sources only."""
from jobs import package,CORE
from pathlib import Path
import sys
def build(job):
    files=['native/'+s+'.py' for s in (CORE+' basepins family localtime single sparse counter codebook traverse rates infer test_cache contracts').split()]+['transfer/ring/hstart.py']
    code="""sys.path.insert(0,str(TEMP/'native'))
sys.path.insert(0,str(TEMP/'transfer'/'ring'))
from hstart import sample,digest
from contracts import t,run,smoke
if os.getenv('CHECK_ASSEMBLY'):smoke()
else:
    t.set_num_threads(3)
    t.set_num_interop_threads(1)
    run(OUT)
"""
    package(files,code,'runs/'+job+'.py')
if __name__=='__main__':build(sys.argv[1])
