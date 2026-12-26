from pathlib import Path
import json
p=Path('demo')
js=json.loads((p/'js_verification.json').read_text())
for lang,variants in js.items():
 for name,stats in variants.items():assert stats['total']==stats['equal']==2974
doc=(p/'index.template').read_text()
doc=doc.replace('href="https://huggingface.co/datasets/mteb/amazon_massive_scenario"','href="https://huggingface.co/datasets/AmazonScience/massive"')
doc=doc.replace('На основе текстов вычислены признаки','Подготовка выборки через <a href="https://huggingface.co/datasets/mteb/amazon_massive_scenario" rel="noreferrer">MTEB</a>. На основе текстов вычислены признаки')
controls={}
for lang in js:
 source=Path('results/e5matched')/(lang+'_1.0.json')
 if source.exists():
  rows=json.loads(source.read_text())
  controls[lang]={t:{z['method']:z['count'] for z in rows if z['task']==t} for t in ('massive','intents')}
if controls:assert set(controls)==set(js)
note='Во всех вариантах использован один и тот же символьный классификатор.'
if controls:
 note='У многоязычной E5 есть доступ к фразам на обоих языках. В первой проверке E5 распознаёт новые команды по английским примерам. Во второй E5 находит пары переводов с помощью взаимно однозначного назначения. По этим парам обучают тот же символьный классификатор, что и при переносе по картам.'
doc=doc.replace('__NEURAL_NOTE__',note).replace('__SAMPLE_STYLE__',(p/'samples.css').read_text()).replace('__SAMPLE_VIEW__',(p/'samples.part').read_text())
for mark,path in [('__WEIGHTS__',Path('data/demo_weights.js')),('__SCORER__',p/'model.js'),('__UI__',p/'ui.js')]:
 code=path.read_text()
 if mark=='__UI__':
  sample='const NEURAL='+json.dumps(controls)+',SAMPLES='+(p/'samples.json').read_text()+';\n'+(p/'samples.js').read_text()
  assert code.count('__SAMPLE_CODE__')==1
  code=code.replace('__SAMPLE_CODE__',sample)
 assert '</script' not in code.lower()
 assert doc.count(mark)==1
 doc=doc.replace(mark,code)
(p/'commands.html').write_text(doc)
print('HTML bytes', (p/'commands.html').stat().st_size)
