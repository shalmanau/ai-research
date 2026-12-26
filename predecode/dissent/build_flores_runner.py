"""Write a standalone CPU packet generator. No code is run outside this directory."""
from pathlib import Path
src=Path('kaggle_e5.py').read_text()
a=src[:src.index('def requests_list')]
b=src[src.index('class E5:'):src.index('def run():')]
c=Path('flores_packets.py').read_text().split('from pathlib import PurePosixPath')[1]
c='from pathlib import PurePosixPath'+c.split("if __name__=='__main__':")[0]
footer='''
def run_all():
 with tempfile.TemporaryDirectory() as tmp:
  weights=Path(tmp)
  tasks=[(MODEL+k,weights/k,h) for k,h in HASH.items()]
  with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(download,tasks))
  file=weights/'flores200_dataset.tar.gz'
  with requests.get(URL,timeout=180,stream=True) as resp:
   resp.raise_for_status()
   with file.open('wb') as f:
    for block in resp.iter_content(2**20):f.write(block)
  assert digest(file)==SHA
  # The first language is run locally to cross-check the full pipeline.
  generate(weights,file,Path.cwd(),cores=min(4,os.cpu_count() or 1),names=LANGS[1:])
if __name__=='__main__':run_all()
'''
dst=Path('data/flores_kaggle.py')
code=a+b+c+footer
compile(code,str(dst),'exec')
dst.write_text(code)
print(dst,len(code))
