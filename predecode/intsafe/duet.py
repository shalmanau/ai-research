"""Explicit list of the processes in an evaluation bundle. Do not lose one result if another fails."""
from pathlib import Path
import sys,subprocess
def main(out,*tasks):
    for task in tasks:
        if task=='deberta':args=['intsafe.known_deberta',out]
        elif task in ('smol','qwen','medium','qwen3'):
            args=['intsafe.decoder',str(Path(out)/('cz-'+task+'.json.gz')),task,'32','192','1','AUTO','2']
        else:raise KeyError(task)
        proc=subprocess.run([sys.executable,'-B','-u','-m',*args])
        print('process',task,proc.returncode,flush=True)
if __name__=='__main__':main(*sys.argv[1:])
