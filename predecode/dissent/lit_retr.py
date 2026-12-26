import requests,concurrent.futures as cf,xml.etree.ElementTree as ET, time
from pathlib import Path
terms=['all:"cross-lingual" AND all:"sentence retrieval" AND all:"word embeddings"', 'all:"cross-lingual" AND all:"static embeddings" AND all:"sentence"', 'all:"bitext" AND all:"unsupervised" AND all:"lexicon"', 'all:"parallel" AND all:"sentences" AND all:"assignment" AND all:"bilingual"', 'all:"sentence retrieval" AND all:"optimal transport" AND all:"multilingual"', 'all:"static embeddings" AND all:"sentence transformers"']
for i,q in enumerate(terms):
 try:
  r=requests.get('https://export.arxiv.org/api/query',params={'search_query':q,'sortBy':'relevance','max_results':16},timeout=15)
  p=Path('lit')/f'retr{i}.xml'
  if r.ok:p.write_bytes(r.content)
  print(i,r.status_code,len(r.content),flush=True)
  for a in ET.fromstring(r.text).findall('{*}entry'):
   print(a.findtext('{*}id').split('/')[-1],' '.join(a.findtext('{*}title').split()),flush=True)
 except Exception as e:print(type(e))
 time.sleep(3.2)
