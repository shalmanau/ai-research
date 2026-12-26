"""Freeze the standalone architecture experiment before remote execution."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).absolute().parents[1]/'cortex'))
from pack import files,package
def freeze(dest,body,more=()):
    src=files+['folding/'+f+'.py' for f in ['calibration_trace','regress','methods','dual','fuse',*more]]
    package(src,"sys.path.insert(0,str(TEMP/'folding'))\n"+body,'runs/'+dest+'.py')
if __name__=='__main__':freeze('folddev','from dev import main\nmain(OUT)',['dev'])
