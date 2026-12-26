"""Build one HTML file with 24 paths and an offline WebAssembly interpreter of the original checkpoint."""
from pathlib import Path
import json,re,hashlib
D=Path(__file__).resolve().parent
def read(file):return (D/file).read_text('utf8')
def js(v):return json.dumps(v,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
def build():
    dest=D.parent/'lab.html'
    weights=json.loads(read('spec.json'))
    data=json.loads(read('observations.json'))
    assert len(data['sentences'])==24 and len(weights['checks'])==55
    assert all(len(e['scores'])==26 for e in data['sentences'])
    app=read('app.js')
    assert '</script' not in app
    model='https://huggingface.co/'+weights['title']
    worker='\n'.join(read(x+'.js') for x in ('codec','decoder','worker'))
    vals=dict(CHECKPOINT=model+'/resolve/'+weights['revision'],MODEL=model+'/tree/'+weights['revision'],
      REV=weights['revision'],SHA=weights['sha'],STYLE=read('style.css'),APP=app,DATA=js(data),META=js(weights),SOURCE=js(worker))
    html=re.sub('__([A-Z]+)__',lambda m:vals[m.group(1)],read('index.src'))
    assert not re.findall(r'__[A-Z]+__',html) and html.count('</script>')==2
    dest.write_text(html,'utf8')
    print(dest.name,dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())
if __name__=='__main__':build()
