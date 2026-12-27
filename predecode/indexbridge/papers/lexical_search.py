from xml.etree import ElementTree as ET
import requests,time,json
allr={}
for term in ['ti:"Pseudo-Relevance Feedback" AND abs:"dense"','abs:"BM25" AND abs:"query embeddings" AND abs:"fusion"','abs:"retrieval" AND abs:"query representation" AND abs:"ridge regression"','ti:"retrieval" AND abs:"lexical" AND abs:"regularization" AND abs:"dense"','abs:"retrieval" AND abs:"initial retrieval" AND abs:"query embedding"','abs:"query" AND abs:"Rocchio" AND abs:"dense retrieval"','abs:"upgrading" AND abs:"embedding" AND abs:"retrieval" AND abs:"index"']:
 try:
  r=requests.get('https://export.arxiv.org/api/query',params={'search_query':term,'max_results':16,'sortBy':'relevance'},timeout=16)
  q=ET.fromstring(r.content)
  matches=[]
  for t in q.findall('{*}entry'):
   link=t.findtext('{*}id');k=link.split('/')[-1]
   a={'title':' '.join(t.findtext('{*}title').split()),'summary':' '.join(t.findtext('{*}summary').split()),'url':link}
   if k not in allr:matches.append(k+' '+a['title'])
   allr[k]=a
  print(term,r.status_code,len(matches),*matches[:6],sep='\n',flush=True)
  with open('papers/lexical.json','w') as f:json.dump(allr,f,ensure_ascii=False,indent=1)
 except Exception as e:print(e)
 time.sleep(3.1)
