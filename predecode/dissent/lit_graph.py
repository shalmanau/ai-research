import requests,concurrent.futures as cf,xml.etree.ElementTree as ET, time
from pathlib import Path
terms=['all:"unsupervised" AND all:"bitext" AND all:"mining"', 'all:"unsupervised" AND all:"sentence alignment"', 'all:"parallel sentences" AND all:"graph matching"', 'all:"graph" AND all:"cross-lingual sentence retrieval"', 'all:"bilingual" AND all:"graph matching" AND all:"language"', 'all:"unsupervised sentence" AND all:"cross-lingual"', 'all:"Gromov-Wasserstein" AND all:"parallel sentences"', 'all:"bilingual sentence alignment"']
for i,q in enumerate(terms):
 try:
  r=requests.get('https://export.arxiv.org/api/query',params={'search_query':q,'sortBy':'relevance','max_results':16},timeout=15)
  p=Path('lit')/f'graph{i}.xml'
  if r.ok:p.write_bytes(r.content)
  print(i,r.status_code,len(r.content),flush=True)
  for a in ET.fromstring(r.text).findall('{*}entry'):
   print(a.findtext('{*}id').split('/')[-1],' '.join(a.findtext('{*}title').split()),flush=True)
 except Exception as e:print(type(e))
 time.sleep(3.2)
