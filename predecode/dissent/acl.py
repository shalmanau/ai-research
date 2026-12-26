import os,re,gzip,requests
p='data/acl.bib.gz'
if not os.path.exists(p):
 r=requests.get('https://aclanthology.org/anthology+abstracts.bib.gz',timeout=120);r.raise_for_status()
 open(p,'wb').write(r.content)
def entries():
 chunks=[]
 for line in gzip.open(p,'rt'):
  if line.startswith('@'):
   if chunks:yield ''.join(chunks)
   chunks=[]
  chunks.append(line)
 if chunks:yield ''.join(chunks)
def field(row,query):
 z=re.search('^    '+query+' = "(.*)"',row,re.M)
 return z[1].replace('{','').replace('}','') if z else ''
def test(row):
 t=field(row,'title');a=field(row,'abstract');z=t+' '+a
 f=lambda a,z=z:re.search(a,z,re.I)!=None
 mention=f('unsupervised|without training|without parallel|training.free|seedless|unpaired|without .*(?:pre-trained|pretrained|dictionary|seed)|without linguistic')
 topic=f('bitext mining|parall?el sentence|sentence alignment|bitext alignment|bilingual sentence|cross.lingual sentence|cross.lingual retrieval')
 method=f('graph matching|graph alignment|graph isomorph|Gromov|structural similarity|monolingual similarity|topolog|bipartite graph|matrix alignment|graph.based')
 if topic and (method or mention) or (method and f('cross.lingual|lexicon induction',t)):
  return f"{'*' if method else '-'} {field(row,'url')} {t}\n{a}\n"
with open('lit/acl.txt','w') as f:
 for row in entries():
  r=test(row)
  if r:f.write(r)
