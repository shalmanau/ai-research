"""Build one HTML file with 24 paths and an offline WebAssembly interpreter of the original checkpoint."""
from pathlib import Path
import json,re,hashlib
D=Path(__file__).resolve().parent
def read(file):return (D/file).read_text('utf8')
def js(v):return json.dumps(v,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
def reference():
    doc=json.loads(read('observations.json'))
    alternate=json.loads(read('../weight/recordings.json'))
    assert len(alternate['prompts'])==len(doc['sentences'])
    for row,added in zip(doc['sentences'],alternate['prompts']):
        assert row['ids']==added['ids'] and row['prompt']==added['text']
        for k,r in added['rows'][0]['top'].items():
            top=row['scores'][k]['tops'][0]
            assert top[0]==r[0][0] and abs(top[1]-r[0][1])<.0002,(k,top,r[0])
        for name,r in zip(('weight','feedback','delay'),added['rows'][1:]):
            for k,vals in r['top'].items():
                row['scores'][name+'@'+k]={'tops':[[i,p] for i,p,v in vals[:6]]}
    for key,value in alternate['lex'].items():
        assert doc['gloss'].get(key,value)==value
        doc['gloss'][key]=value
    return doc
def build():
    dest=D.parent/'lab.html'
    weights=json.loads(read('spec.json'))
    data=reference()
    assert len(data['sentences'])==24 and len(weights['checks'])==55
    assert all(len(e['scores'])==47 for e in data['sentences'])
    app=read('app.js')
    assert '</script' not in app
    model='https://huggingface.co/'+weights['title']
    worker='\n'.join(read(x+'.js') for x in ('codec','decoder','physical','worker'))
    vals=dict(CHECKPOINT=model+'/resolve/'+weights['revision'],MODEL=model+'/tree/'+weights['revision'],
      REV=weights['revision'],SHA=weights['sha'],STYLE=read('style.css'),APP=app,DATA=js(data),META=js(weights),SOURCE=js(worker))
    html=re.sub('__([A-Z]+)__',lambda m:vals[m.group(1)],read('index.src'))
    assert not re.findall(r'__[A-Z]+__',html) and html.count('</script>')==2
    dest.write_text(html,'utf8')
    print(dest.name,dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())
if __name__=='__main__':build()
