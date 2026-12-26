import requests,xml.etree.ElementTree as ET,time
queries=['ti:"graph matching" AND all:"profiles"', 'ti:"graph matching" AND all:"Sinkhorn"', 'all:"Gromov-Wasserstein" AND all:"sentence" AND all:"alignment"','all:"unsupervised" AND all:"bitext" AND all:"graph"', 'ti:"unsupervised" AND ti:"graph matching" AND all:"network"','all:"unpaired" AND all:"sentence" AND all:"alignment"','ti:"seedless" AND ti:"graph matching"', 'all:"unsupervised" AND all:"translation" AND all:"graph alignment"']
for j,q in enumerate(queries):
 try:
  r=requests.get('https://export.arxiv.org/api/query',params={'search_query':q,'sortBy':'relevance','max_results':24},timeout=14); r.raise_for_status()
  open('lit/more'+str(j)+'.xml','wb').write(r.content)
  for a in ET.fromstring(r.text).findall('{*}entry'):print(j,a.findtext('{*}id').split('/')[-1],' '.join(a.findtext('{*}title').split()),flush=True)
 except Exception as e:print(e)
 time.sleep(3.2)
