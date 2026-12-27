"""Save local PDFs and layout-preserving text for a manual reading."""
import time,requests,subprocess,re,sys,pathlib
p=pathlib.Path('local/papers')
p.mkdir(exist_ok=True,parents=True)
for id in sys.argv[1:]:
 assert re.fullmatch(r'\d{4}\.\d{4,5}(v\d+)?',id)
 if (p/(id+'.txt')).exists():continue
 try:
  r=requests.get('https://arxiv.org/pdf/'+id,timeout=60)
  r.raise_for_status()
  assert r.content.startswith(b'%PDF')
  f=p/(id+'.pdf')
  f.write_bytes(r.content)
  subprocess.run(['pdftotext','-layout',str(f),str(p/(id+'.txt'))],check=True)
  print(id,len(r.content),flush=True)
 except Exception as e: print(id,e,flush=True)
 time.sleep(3.2)
