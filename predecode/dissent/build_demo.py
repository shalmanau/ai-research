from pathlib import Path
import json
p=Path('demo')
js=json.loads((p/'js_verification.json').read_text())
for lang,variants in js.items():
 for name,stats in variants.items():assert stats['total']==stats['equal']==2974
doc=(p/'index.template').read_text()
doc=doc.replace('href="https://huggingface.co/datasets/mteb/amazon_massive_scenario"','href="https://huggingface.co/datasets/AmazonScience/massive"')
doc=doc.replace('На основе текстов вычислены признаки','Подготовка выборки через <a href="https://huggingface.co/datasets/mteb/amazon_massive_scenario" rel="noreferrer">MTEB</a>. На основе текстов вычислены признаки')
for mark,path in [('__WEIGHTS__',Path('data/demo_weights.js')),('__SCORER__',p/'model.js'),('__UI__',p/'ui.js')]:
 code=path.read_text();assert '</script' not in code.lower()
 assert doc.count(mark)==1
 doc=doc.replace(mark,code)
(p/'commands.html').write_text(doc)
print('HTML bytes', (p/'commands.html').stat().st_size)
