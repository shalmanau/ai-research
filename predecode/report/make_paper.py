"""Build the Russian brief from the frozen audit tables."""
from pathlib import Path
import csv,hashlib,sys,json,html
from markupsafe import Markup
from jinja2 import Environment,FileSystemLoader,StrictUndefined
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'report'
GIT='https://github.com/shalmanau/ai-research'
PRE=GIT+'/blob/research/predecode-reading/predecode/'
def table(name):return list(csv.DictReader((ROOT/'results'/(name+'.csv')).open()))
def n(x,d=0):return f'{float(x):,.{d}f}'.replace(',',' ').replace('.',',')
def get(col,**fields):
    vals=[r for r in col if all(r[k]==v for k,v in fields.items())]
    assert len(vals)==1,(fields,len(vals))
    return vals[0]
def read(preview=False):
    df=table('df-summary')
    df0=get(df,arm='base',domain='all')
    dff=get(df,arm='aligned',domain='all')
    assert df0['outside']=='646' and df0['flips']=='200' and dff['logit_changed']=='0'
    assert int(dff['total_logits'])==150994944 and dff['cache_mismatch']=='0'
    dc=table('dc-summary')
    assert len(dc)==9 and all(int(r['reject'])==int(r['kv_changed'])==int(r['logit_changed'])==0 for r in dc if r['arm']=='aligned')
    for study,k,x in [('dh-summary','tv_above',92),('dh-forced-summary','forced_over_1',38)]:
        assert int(get(table(study),arm='base')[k])==x
    dg=table('dg-certificates')
    for tag,i,t,terms,z in [('smol',2569,'1.0',16,1024990571852),('smol',674,'0.5',3,1139441075860),('qwen',1882,'1.0',16,1009076594511)]:
        assert int(get(dg,model=tag,document=str(i),terms=str(terms),temperature=t)['trillionths'])==z
    di=table('di-forced-summary') if (ROOT/'results/di-forced-summary.csv').exists() else []
    dj=table('dj-summary') if (ROOT/'results/dj-summary.csv').exists() else []
    if not preview:assert di and dj
    if di:
        di=get(di,arm='all',T='1.0')
        assert int(di['n'])==192
    if dj:
        dj={k:get(dj,arm=k,domain='all') for k in ('base','aligned','serial')}
        assert all(int(v['n'])==96 for v in dj.values())
    dk={r['arm']:r for r in table('dk-summary')}
    assert dk['base']['visible']=='11' and dk['aligned']['kv']==dk['aligned']['logits']=='0'
    dl=table('dl-summary') if (ROOT/'results/dl-summary.csv').exists() else []
    if not preview:assert len(dl)==14
    batch=[]
    for tag,label in [('smol','SmolLM2‑135M'),('qwen','Qwen2.5‑0.5B')]:
        rows=[r for r in dl if r['tag']==tag]
        if rows:
            batch.append((label,get(rows,arm='base2',ref='base'),get(rows,arm='fixed2',ref='fixed'),
               get(rows,arm='base',ref='serial'),get(rows,arm='fixed',ref='serial'),get(rows,arm='serial',ref='serial')))
    dm=table('dm-summary')
    factorial=[]
    for arm,q,h in [('base','Общая','Общая'),('head','Общая','Раздельная'),('local','Своя','Общая'),('fixed','Своя','Раздельная')]:
        u=get(dm,arm=arm+'2',ref=arm)
        v=get(dm,arm=arm,ref='serial')
        assert int(u['visible'])==(62 if q=='Общая' else 0)
        factorial.append((q,h,u,v))
    dn=table('dn-summary') if (ROOT/'results/dn-summary.csv').exists() else []
    if not preview:assert dn
    if dn:
        both=get(dn,arm='local2',ref='local')
        dn={k:get(dn,arm=k,ref='serial') for k in ('base','local','fixed','serial')}|{'peers':both,'over':get(dn,arm='base',ref='local')}
    extra=ROOT/'results/di-certified.json'
    proof=json.loads(extra.read_text()) if extra.exists() else None
    if not preview:assert proof
    groups=[('arc','ARC Easy'),('gsm','GSM8K'),('human','HumanEval'),('mbpp','MBPP'),('all','Всего')]
    return dict(pre=PRE,git=GIT,tree=PRE.replace('/blob/','/tree/'),di=di,dj=dj,proof=proof,dk=dk,batch=batch,dm=factorial,dn=dn,
        df=[(label,*(get(df,domain=g,arm=a) for a in ('base','local','aligned'))) for g,label in groups],
        main=df0,fast=dff,dc=dc,preview=preview)
def render(preview=False):
    cache=ROOT/'cache'/'paper';cache.mkdir(parents=True,exist_ok=True)
    env=Environment(loader=FileSystemLoader(OUT),undefined=StrictUndefined,autoescape=True,trim_blocks=True,lstrip_blocks=True)
    env.filters['n']=n
    env.filters['notes']=lambda x:Markup(html.unescape(str(x)))
    doc=env.get_template('paper.template').render(**read(preview),css=(OUT/'paper.css').read_text())
    (cache/'draft.html').write_text(doc)
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--disable-dev-shm-usage','--disable-background-networking'])
        page=browser.new_page(viewport=dict(width=794,height=1123),device_scale_factor=1,locale='ru-RU')
        page.set_default_timeout(120000)
        page.emulate_media(media='print')
        page.set_content(doc,timeout=120000)
        page.evaluate('() => document.fonts.ready')
        result=page.evaluate("""() => {
            const pages=Array.from(document.querySelectorAll('section.sheet'));
            return pages.map((p,j)=>{
                const b=s=>s.getBoundingClientRect();
                const foot=p.querySelector('.foot'),bottom=p.querySelector('.bottom'),content=p.querySelector('.content');
                p.querySelector('.bottom b').textContent=String(j+1).padStart(2,'0')+' / '+String(pages.length).padStart(2,'0');
                const extent=Math.max(b(content).bottom,...Array.from(content.children).map(x=>b(x).bottom));
                const overflow=Array.from(p.querySelectorAll('td,th,div,pre,p,li,h1,h2')).filter(x=>x.offsetWidth>0&&x.scrollWidth>x.offsetWidth+2).map(x=>x.textContent.trim().slice(0,40));
                return [p.id,Math.floor(b(foot).top-extent),overflow];
            })
        }""")
        print('gap in pixels above notes',result,flush=True)
        if not preview:
            assert not any(w<5 or over for _,w,over in result),result
        output=cache/'testing.pdf' if preview else OUT/'research.pdf'
        a=page.pdf(path=str(output),prefer_css_page_size=True,print_background=True,tagged=True,outline=True)
        browser.close()
    import fitz
    with fitz.open(output) as pdf:
        assert len(pdf)==len(result)
        links=sum(len(p.get_links()) for p in pdf)
        print(output.name,len(a),len(result),'pages',links,'links',hashlib.sha256(a).hexdigest())
        if not preview:
            assert len(result)>=10 and links>=30
            assert 'undefined' not in doc and '????' not in doc
        for i,p in enumerate(pdf):
            if not preview:assert len(p.get_text())>=700
            p.get_pixmap(matrix=fitz.Matrix(.98,.98),alpha=False).save(cache/(result[i][0]+'.png'))
if __name__=='__main__':render('--draft' in sys.argv)
