import requests,concurrent.futures as cf
from pathlib import Path
src={
'GH':'https://raw.githubusercontent.com/mhagiwara/github-typo-corpus/master/README.md',
'Birkbeck':'https://www.dcs.bbk.ac.uk/~ROGER/corpora.html',
'wiki':'https://www.dcs.bbk.ac.uk/~ROGER/wikipedia.dat',
'aspell':'https://www.dcs.bbk.ac.uk/~ROGER/aspell.dat',
'Mitton':'https://www.dcs.bbk.ac.uk/~ROGER/birkbeck.dat',
'bea2019':'https://www.cl.cam.ac.uk/research/nl/bea2019st/data/wi+locness_v2.1.bea19.tar.gz',
'BEAPage':'https://www.cl.cam.ac.uk/research/nl/bea2019st/',
'J':'https://huggingface.co/api/datasets/jhu-clsp/jfleg',
'misc':'https://huggingface.co/api/datasets?search=spelling%20correction&limit=35',
'github':'https://huggingface.co/api/datasets?search=github%20typo&limit=10',
'typo':'https://huggingface.co/api/datasets?search=typos&limit=40',
'vse':'https://huggingface.co/api/datasets?search=spellcheck&limit=40',
'locness':'https://huggingface.co/api/datasets?search=locness&limit=10'}
def check(s):
 try:
  r=requests.get(src[s],timeout=45)
  print(s,r.status_code,len(r.content),flush=True)
  if r.ok:
   Path('cache/spell',s).write_bytes(r.content)
   if '?search=' in src[s]:print(s,[x['id'] for x in r.json()],flush=True)
 except Exception as e: print(e)
with cf.ThreadPoolExecutor(6) as pool:list(pool.map(check,src))
