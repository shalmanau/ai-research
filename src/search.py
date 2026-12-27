"""Log discovery queries, including failures. Titles and abstracts are candidates only."""
import argparse, csv, datetime as dt, json, time
from pathlib import Path
import xml.etree.ElementTree as ET
import requests

def norm(s):return ' '.join((s or '').split())
def arxiv(q,n,order):
    p={'search_query':q, 'start':0,'max_results':n,'sortBy':order,'sortOrder':'descending'}
    r=requests.get('https://export.arxiv.org/api/query',params=p,timeout=45)
    r.raise_for_status()
    root=ET.fromstring(r.content)
    def get(e,t):return norm(e.findtext('{*}'+t))
    records=[]
    for e in root.findall('{*}entry'):
        records.append(dict(id=get(e,'id').split('/')[-1],date=get(e,'published')[:10],title=get(e,'title'),
            authors=[get(a,'name') for a in e.findall('{*}author')],abstract=get(e,'summary'),url=get(e,'id').replace('http:','https:')))
    return records, root.findtext('{*}totalResults'),r.url
def oreview(q,n,order):
    r=requests.get('https://api2.openreview.net/notes/search',params={'term':q,'limit':min(n,100)},timeout=40)
    r.raise_for_status()
    records=[]
    for d in r.json()['notes']:
        def get(k):return d['content'].get(k,{}).get('value','')
        if not get('title'): continue
        records.append(dict(id=d['id'],date=dt.datetime.fromtimestamp(d['cdate']/1000,dt.UTC).date().isoformat() if d.get('cdate') else '',title=norm(get('title')),authors=get('authors'),abstract=norm(get('abstract')),url='https://openreview.net/forum?id='+d['forum']))
    return records,r.json().get('count'),r.url
def hfpapers(q,n,order):
    r=requests.get('https://huggingface.co/api/papers/search',params={'q':q,'limit':n},timeout=35)
    r.raise_for_status()
    records=[]
    for m in r.json()[:n]:
        d=m['paper']
        records.append(dict(id=d['id'],date=d['publishedAt'][:10],title=norm(d['title']),authors=[a['name'] for a in d['authors']],abstract=norm(d['summary']),url='https://arxiv.org/abs/'+d['id']))
    return records,len(r.json()),r.url
def openalex(q,n,order):
    r=requests.get('https://api.openalex.org/works',params={'search':q,'per_page':min(n,100),'select':'title,doi,publication_date,open_access,id,authorships'},timeout=40)
    r.raise_for_status()
    records=[]
    for d in r.json()['results']:
        records.append(dict(id=d['id'],date=d['publication_date'],title=norm(d['title']),authors=[a['author']['display_name'] for a in d['authorships']],abstract='',url=d['doi'] or d['id']))
    return records,r.json()['meta']['count'],r.url
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('spec',type=Path)
    a.add_argument('--dest',type=Path,default=Path('local/search'))
    args=a.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    for key,engine,n,order,q in csv.reader(args.spec.open(),delimiter='\t'):
        if key.startswith('#'):continue
        dst=args.dest/(key+'.json')
        if dst.exists() and 'error' not in json.loads(dst.read_text()):continue
        d={'date':dt.datetime.now(dt.UTC).isoformat(),'query':q,'source':engine,'order':order,'requested':int(n)}
        try:
            records,total,url={'ax':arxiv,'or':oreview,'hf':hfpapers,'oa':openalex}[engine](q,int(n),order)
            d.update({'total':total,'url':url,'records':records})
            print(key,len(records),total,flush=True)
        except Exception as e:
            d['error']=str(e)[:320]
            print(key,d['error'],flush=True)
        dst.write_text(json.dumps(d,ensure_ascii=False,indent=2))
        time.sleep(3.2 if engine=='ax' else 1)

