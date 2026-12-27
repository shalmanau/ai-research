"""Build a private validation script with code and frozen public file revision references."""
from intsafe.package_cj import code
import sys
def build(job,tag='smol',offset=32,count=192,prec=1,threads=2):
    if tag not in ('smol','medium','qwen','qwen3','gpt'):raise ValueError(tag)
    files=['intsafe/'+f for f in ('prefix.py','decoder.py','decoder_files.json')]
    config=','.join(repr(str(x)) for x in (offset,count,prec,'AUTO',threads))
    code(files,"'intsafe.decoder',str(out/'cz-"+tag+".json.gz'),"+repr(tag)+','+config,job)
if __name__=='__main__':build(*sys.argv[1:])
