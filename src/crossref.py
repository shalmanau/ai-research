"""Small Crossref queries with caching and explicit rate limiting."""
import csv,requests,json,datetime as dt,sys,time
from pathlib import Path
src=Path(sys.argv[1])
dest=Path("local/search")
dest.mkdir(parents=True,exist_ok=True)
for key,engine,n,order,q in csv.reader(src.open(),delimiter='\t'):
    if engine!='oa':continue
    f=dest/('cr_'+key+'.json')
    if f.exists():continue
    response=requests.get('https://api.crossref.org/works',params={'query.bibliographic':q.replace('"',''),'rows':min(25,int(n)),'select':'DOI,title,author,issued'},timeout=35)
    if response.status_code!=200:
        print(response.status_code,response.headers.get('Retry-After'));break
    j=response.json()['message']
    records=[dict(id=e['DOI'],date=str(e.get('issued',{}).get('date-parts',[[None]])[0][0]),
              title=' '.join(e.get('title',[])),authors=[a.get('family','') for a in e.get('author',[])],abstract='',
              url='https://doi.org/'+e['DOI']) for e in j['items']]
    f.write_text(json.dumps(dict(date=dt.datetime.now(dt.UTC).isoformat(),source='crossref',query=q.replace('"',''),
                      url=response.url,total=j['total-results'],records=records),indent=2))
    print(key,len(records),flush=True)
    time.sleep(3)
