"""Submit one predefined next experiment when the previous remote job exits."""
import time,subprocess,re,sys
from pathlib import Path
assert all(re.fullmatch('[a-z0-9]+',s) for s in sys.argv[1:])
a,b=sys.argv[1:]
while True:
    state=Path('logs',a+'.txt').read_text().split()[-1]
    if state in ['COMPLETE','ERROR','CANCEL']:break
    time.sleep(10)
subprocess.run([sys.executable,'src/operate.py',b,'push'],check=True)
