"""Generate a portable CPU comparator from the checked local modules."""
from pathlib import Path
import hashlib
names='fetch retrieve refine noembed graph geom hidden blind comparators stabilized convex goat tuned ablate run_controls'.split()
header='''"""Offline source bundle for public MASSIVE validation and graph-matching controls.
Defaults to four CPU workers, no account login. Download pinned public data only.
Run with "smoke" to test the numerical interface with n=144.
"""
from pathlib import Path
import sys,os,hashlib,tempfile,shutil,json
SOURCES={}
'''
footer='''
def main():
 output=Path.cwd()
 smoke='smoke' in sys.argv
 workers=int(os.environ.get('CONTROL_WORKERS',1 if smoke else 4))
 with tempfile.TemporaryDirectory() as loc:
  root=Path(loc)
  (root/'data').mkdir()
  if smoke:
   for lang in ('de','en'):
    for split in ('test','validation'):
     p=output/'data'/f'massive-{lang}-{split}.json.gz'
     if p.exists():shutil.copyfile(p,root/'data'/p.name)
  for filename,text in SOURCES.items():
   (root/filename).write_text(text)
  sys.path.insert(0,str(root))
  try:
   os.chdir(root)
   import run_controls
   run_controls.run(smoke=smoke,workers=workers)
   info={k:hashlib.sha256(v.encode()).hexdigest() for k,v in SOURCES.items()}
   (root/'results'/'extra_sources.json').write_text(json.dumps(info,indent=2))
   out=output/('massive_controls_smoke' if smoke else 'massive_controls')
   p=Path(shutil.make_archive(str(out),'zip',root/'results'))
   print('saved',p.name,p.stat().st_size,flush=True)
  finally:
   os.chdir(output)
if __name__=='__main__':main()
'''
parts=[]
for name in names:
 p=Path(name+'.py');text=p.read_text()
 assert "'''" not in text
 parts.append("SOURCES["+repr(p.name)+"]=r'''"+text+"'''\n")
p=Path('kaggle_controls.py');p.write_text(header+''.join(parts)+footer)
print(p,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())
