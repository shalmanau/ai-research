from pathlib import Path
import sys
for line in sys.stdin:
 key,cmd=line.strip().split(' ',1)
 assert key[0].isdigit() and key.replace('_','').isalnum() and cmd.split()[0].endswith('.py')
 assert not list(Path('queue').glob(key+'.*'))
 p=Path('queue')/(key+'.txt')
 p.write_text(cmd+'\n')
 p.replace(p.with_suffix('.pending'))
