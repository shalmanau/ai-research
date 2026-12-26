"""Show state transitions of our local jobs only."""
from pathlib import Path
import time,os
def state():
    x={}
    for file in sorted(Path('logs').glob('*.txt')):
        if file.stem in ['kaggle','validate','testsmoke','corpus','minifit']:continue
        txt=file.read_text().split()
        if txt:x[file.stem]=txt[-1]
    x['local']=Path('logs/local.log').read_text().splitlines()[-1][:60]
    if Path('logs/minifit.txt').exists():x['mini']=Path('logs/minifit.txt').read_text()[-125:]
    return x
old=state();print(time.strftime('%T'),old,flush=True)
for k in range(int(os.getenv('PERIOD',30))):
    time.sleep(3)
    new=state()
    if old!=new:
        print(time.strftime('%T'),{k:v for k,v in new.items() if old.get(k)!=v},flush=True)
        if os.getenv('FIRST'):break
        old=new
