from xml.etree import ElementTree as ET
import requests,time,json
allr={}
for term in ['"embedding migration"','"cross-model retrieval"','"cross-model latent retrieval"','"embedding conversion"','"backward-compatible retrieval"','"backward compatible" AND all:"retrieval"','"re-embedding" AND all:"index"','"vector database" AND all:"migration"','"heterogeneous" AND all:"retrieval" AND all:"alignment"']:
 try:
  r=requests.get('https://export.arxiv.org/api/query',params={'search_query':'all:'+term,'max_results':16,'sortBy':'relevance'},timeout=16)
  q=ET.fromstring(r.content)
  matches=[]
  for t in q.findall('{*}entry'):
   link=t.findtext('{*}id');k=link.split('/')[-1]
   a={'title':' '.join(t.findtext('{*}title').split()),'summary':' '.join(t.findtext('{*}summary').split()),'url':link}
   if k not in allr:matches.append(k+' '+a['title'])
   allr[k]=a
  print(term,r.status_code,len(matches),*matches[:6],sep='\n',flush=True)
  with open('papers/search.json','w') as f:json.dump(allr,f,ensure_ascii=False,indent=1)
 except Exception as e:print(e)
 time.sleep(3.1)
