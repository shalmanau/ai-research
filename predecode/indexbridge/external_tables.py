"""Publish paired, per-question metrics for the predeclared external transfer test."""
import json
from pathlib import Path
from tables import Table,pct,interval,read

ROOT=Path('external')
TASKS=(('scidocs','SciDocs'),('doris','DORIS-MAE'))
METHODS=(('raw','BM25 без стемминга'),('bm','BM25 со стеммингом'),
         ('title','BM25 с удвоением заголовка'),('rm3','RM3'),('lex_L','Лексический L'))
INDEXES=(('mini','M','e5','E'),('e5','E','mini','M'))
SYSTEMS=(('dense','Штатный косинус'),('hybrid','Штатный гибрид'),('projection','P'),
         ('rocchio','Первые 10 документов BM25'),('L','L'),('F','F'),
         ('principal','P, 128 осей по 4 бита'),('lexical','P, 128 лексических осей по 4 бита'),
         ('pq','P, произведение кодовых книг'))

def write():
 t=Table()
 t.p('# Проверка отключения на двух других коллекциях')
 t.p('Центральная гипотеза проверяется на SciDocs один раз при фиксированных настройках. DORIS-MAE даёт отдельную проверку при заранее отобранных сложных кандидатах. Параметры, порядок разрешения ничьих и обработка дробной разметки заданы в [протоколе](THIRD_PROTOCOL.md) и [дополнении](THIRD_DETAILS.md). Исходные данные привязаны к [открытым ревизиям](external_input.json).')
 t.p('M означает all-MiniLM-L6-v2, E означает multilingual-e5-small. Штатный гибрид суммирует стандартизованные оценки BM25 со стеммингом и косинус текущей модели. P проектирует оценки слов через старую таблицу документов и складывает их с исходным лексическим баллом. L использует частоты слов у соседей, F смешивает L и P по числу редких терминов запроса. Для вариантов P, L и F вызовы моделей не требуются. Модели использованы для подготовки старого индекса и расчёта эталонной выдачи.')
 t.p('Показатели приведены в процентах. Для nDCG@10 используется исходная шкала релевантности с линейным весом. Столбец «Максимум» показывает долю вопросов, где хотя бы один кандидат максимальной релевантности попал в первую десятку. Разности приведены в процентных пунктах с парными 95% интервалами по 2 000 выборкам вопросов с возвращением.')
 for task,name in TASKS:
  f=ROOT/f'{task}_audit.json'
  if not f.exists():continue
  meta=json.loads(f.read_text())
  rows={r['method']:r for r in read(ROOT/f'{task}_summary.csv')}
  pairs={(r['a'],r['b']):r for r in read(ROOT/f'{task}_pairs.csv')}
  def ci(a,b):return interval(pairs[a,b],'ndcg','ndcg_lo','ndcg_hi')
  def low(a,b):return float(pairs[a,b]['ndcg_lo'])
  assert len(rows)==meta['methods']
  t.p('## '+name)
  t.p(f"Число запросов {meta['queries']}, документов {meta['documents']}. На каждый запрос приходится от {meta['min_candidates']} до {meta['max_candidates']} кандидатов. Положительных пар {meta['positive']}. Совпадений идентификаторов запроса и документа {meta['self_ids']}. Повторов нормализованного текста среди документов {meta['duplicate_docs']}, среди вопросов {meta['duplicate_queries']}.")
  t.p(f"При сравнении с текстами ранее использованных SciFact и NFCorpus найдено совпавших вопросов {meta['common_queries']}, документов {meta['common_docs']}. Запросов, для которых совпавшая статья имеет положительную оценку, {meta['shared_relevant']}. Сравнение полных нормализованных строк не исключает других форм публикации сходного текста.")
  if task=='doris':
   t.p('В DORIS-MAE используются только перечисленные в разметке кандидаты. Почти все имеют положительный вес. Полнота и MRR поэтому слабо различают методы. Сравнение с опубликованными числами других протоколов здесь некорректно.')
  t.header('Метод','nDCG@10','Полнота при 100','MRR@10','Максимум')
  def add(k,label):
   r=rows[k]
   t.row(label,*(pct(r[q]) for q in ('ndcg','recall','mrr','highest10')))
  for k,label in METHODS:
   if k in rows:add(k,label)
  for key,tag,_,_ in INDEXES:
   for suffix,label in SYSTEMS:add(key+'_'+suffix,tag+' · '+label)
  t.p()
  t.header('Старый → новый','P − новый гибрид','P − старый гибрид','P − BM25','P − лексический L')
  accept=[]
  for key,tag,new,nt in INDEXES:
   p=key+'_projection';u=new+'_hybrid'
   t.row(tag+' → '+nt,*(ci(p,b) for b in (u,key+'_hybrid','bm','lex_L')))
   accept.append(low(p,u)>-.01 and low(p,'bm')>0 and low(p,'lex_L')>0)
  t.p()
  if task=='scidocs':
   result='выполнен' if all(accept) else 'не выполнен'
   t.p(f'Заранее заданный критерий {result}. В обеих ориентациях нижняя граница разности с новым гибридом должна превышать −1 пункт, с BM25 и лексическим L должна быть положительной. Вариантов перехода, отвечающих всем трём условиям, {sum(accept)} из двух.')
  t.header('Старый индекс','Спектр − P','Лексические оси − P','Кодовые книги − P','Лексические оси − спектр')
  for key,tag,_,_ in INDEXES:
   p=key+'_projection'
   t.row(tag,*(ci(key+'_'+suffix,p) for suffix in ('principal','lexical','pq')),ci(key+'_lexical',key+'_principal'))
  t.p()
  t.p(f"Для спектрального варианта M таблица и масштабы занимают {meta['mini_principal_bytes']} байт без файлового заголовка. При воспроизведении из сохранённых рангов независимо пересчитаны nDCG, MRR и попадания кандидата высшей оценённости в {meta['checks']} выдачах. Максимальное расхождение {meta['max_error']:.2g}. Полноту проверили на допустимые значения и совместимость с первой десяткой. Целиком первые сто позиций не сохранялись.")
  t.p(f'[Результаты](external/{task}_summary.csv) · [парные сравнения](external/{task}_pairs.csv) · [проверка](external/{task}_audit.json) · [первые десятки](external/{task}_external.npz).')
 t.write('EXTERNAL.md')
if __name__=='__main__':write()
