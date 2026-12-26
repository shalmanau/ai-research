import requests,concurrent.futures as cf,xml.etree.ElementTree as ET, time
from pathlib import Path
terms=['all:"vocabulary transfer" AND all:"language"', 'all:"vocabulary expansion" AND all:"multilingual"', 'all:"vocabulary" AND all:"FOCUS" AND all:"tokenizer" AND all:"transfer"', 'all:"tokenizer transfer" AND all:"training-free"', 'all:"vocabulary adaptation" AND all:"transplant"', 'all:"cross-model" AND all:"token" AND all:"transfer"']
for i,q in enumerate(terms):
 try:
  r=requests.get('https://export.arxiv.org/api/query',params={'search_query':q,'sortBy':'relevance','max_results':16},timeout=15)
  p=Path('lit')/f'lit{i}.xml'
  if r.ok:p.write_bytes(r.content)
  print(i,r.status_code,len(r.content),flush=True)
  for a in ET.fromstring(r.text).findall('{*}entry'):
   print(a.findtext('{*}id').split('/')[-1],' '.join(a.findtext('{*}title').split()),flush=True)
 except Exception as e:print(type(e))
 time.sleep(3.2)
