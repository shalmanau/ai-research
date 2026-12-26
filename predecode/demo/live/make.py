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
    assert meta['mode'] in ('clock','scale') and 'mix' in meta['run']
    if meta['mode']=='scale':
        template=template.replace('Ускорить первое слово','Масштаб состояния').replace('Часы внутри трансформера','Время для каждого слова')
        template=template.replace('длину вектора в служебной позиции','длину векторов во всех позициях')
        template=template.replace('вектор первой позиции на','каждый вектор на')
        template=template.replace('В этой позиции стоит обучаемый служебный вектор. Все введённые слова остаются на месте. В остальных позициях изменение распространяется только через механизм внимания.', 'Этот сигнал действует на все слова и на служебный вектор в начале фразы. На графике приведена только первая позиция.')
        template=template.replace('При увеличении сигнала вектор удлиняется один раз, перед вторым проходом.', 'Перед вторым проходом все позиции однократно меняют масштаб. Здесь показан служебный вектор.')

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
