"""Bundle one self-contained HTML experiment with exact trained weights."""
import sys,base64,json,html,hashlib
from pathlib import Path
src=Path(__file__).absolute().parent
def create(folder,dst,start=None):
    dst=Path(dst);folder=Path(folder)
    template=(src/'index.src').read_text()
    app=(src/'app.js').read_text()
    worker=(src/'engine.js').read_text()+'\n'+(src/'runner.js').read_text()
    assert '</script' not in app+worker
    meta=json.loads((folder/'model.json').read_text())
    assert meta['mode']=='clock' and 'mix' in meta['run']
    body=(folder/'model.f32').read_bytes()
    assert meta['sha']==hashlib.sha256(body).hexdigest()
    for key,value in dict(START=html.escape(start or 'The little boy wanted to play with his red'),
                          APP=app,WORKER=worker,WEIGHTS=base64.b64encode(body).decode(),
                          META=json.dumps(meta,separators=(',',':'),ensure_ascii=True).replace('<','\\u003c'),
                          WASM=base64.b64encode((folder/'matrix.wasm').read_bytes()).decode()).items():
        marker='__'+key+'__'
        assert template.count(marker)==1
        template=template.replace(marker,value)
    dst.write_text(template)
    print(meta['run'],dst,dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest())
if __name__=='__main__':create(*sys.argv[1:])
