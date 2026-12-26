"""Generate all numerals from audited CSVs. No model or corpus is required."""
from pathlib import Path
from tables import Table,read,pct,diff,interval,case
ROOT=Path('reserve')
SPLITS=[('nfcorpus','train'),('nfcorpus','dev'),('scifact','train')]
def get(task,name):return read(ROOT/(task+'_'+name+'.csv'))
def label(task,part):
 name='NFCorpus' if task=='nfcorpus' else 'SciFact'
 return name+' '+('остаток train' if part=='train' else 'dev')
def nav(task):
 name='NFCorpus' if task=='nfcorpus' else 'SciFact'
 return name
def paired(row,cluster=False):return interval(row,'ndcg',* (('cluster_lo','cluster_hi') if cluster else ('ndcg_lo','ndcg_hi')))
def load(task,part,tag=''):
 s={r['method']:r for r in get(task,tag+'summary') if r['split']==part}
 p={(r['a'],r['b']):r for r in get(task,tag+'pairs') if r['split']==part}
 n=s['bm']['n']
 return n,s,p
def primary():
 t=Table()
 t.p('# 3 500 дополнительных вопросов к тем же коллекциям')
 t.p('Все правила были зафиксированы в [предварительном протоколе](RESERVE_PROTOCOL.md) до применения кодировщиков к дополнительным вопросам. [Исходная проверка](ZERO.md) уже использовалась для обнаружения закономерности. Сравнение ниже измеряет её повторяемость на других вопросах внутри тех же двух индексов.')
 t.p('Режим без вызовов требует индекс BM25 со стеммингом на полном тексте и сохранённые векторы документов. Ключевое ограничение — запрос должен содержать известные слова. В таблицах M означает all-MiniLM-L6-v2, E означает multilingual-e5-small. Кодируется не более 256 токенов. Штатный сервис — косинус с вопросом, закодированным той же моделью, плюс BM25. Стандартизация каждого слагаемого одинакова во всех сравнениях. nDCG@10 и полнота указаны в процентах. Для разностей использованы процентные пункты.')
 t.p('P применяет гребневую регрессию оценок BM25 на векторы прежних документов. Для L достаточно списка из 32 соседей каждого документа. F сочетает оба сигнала по числу разных стемов с частотой от одного документа до 10% коллекции. Лексические аналоги L и P используют вместо нейронных векторов полнотекстовое представление TF-IDF той же коллекции.')
 t.p('## Состав измерения')
 t.header('Материал','Вопросов','Групп по документам','Без ранее размеченных релевантных документов¹','Совпадений с текстом или заголовком')
 for task,part in SPLITS:
  n,s,_=load(task,part)
  sets={r['subset']:r for r in get(task,'strata') if r['split']==part and r['method']=='bm'}
  t.row(label(task,part),n,s['bm']['nclusters'],sets.get('no_overlap',{}).get('n',0),sets.get('copy',{}).get('n',0))
 t.p()
 t.p('¹ Запросы из исходной проверки и 96 тренировочных запросов исключены как по идентификатору, так и по нормализованному тексту. В крайней подгруппе дополнительно исключены вопросы, где хотя бы один релевантный документ, включая его нормализованную копию, использован в предыдущей разметке. В NFCorpus таких чистых по документам вопросов мало. Прежние и новые вопросы к одной статье могут быть зависимы. Группы для дополнительного интервала определяются первым документом высшей релевантности в файле разметки.')
 for task,part in SPLITS:
  n,s,p=load(task,part)
  getv=lambda k,m='ndcg':pct(s[k][m])
  title=label(task,part)
  t.p(f'## {title}, {n} вопросов')
  t.header('Режим','nDCG@10','Полнота при 100','MRR@10')
  systems=[('BM25','bm'),('Двойной заголовок','title'),('Псевдообратная связь','rm3'),('Лексический L','lex_L'),
           ('Лексический P','lex_projection'),('Полный сервис M','mini_hybrid'),('Полный сервис E','e5_hybrid')]
  for k,key in (('M','mini'),('E','e5')):
   systems+=[(k+' · Роккио',key+'_rocchio'),(k+' · P',key+'_projection'),(k+' · L',key+'_L'),(k+' · F',key+'_F')]
  for name,k in systems:
   t.row(name,getv(k),getv(k,'recall'),getv(k,'mrr'))
  t.p()
  t.p('Парные 95% интервалы для P. Первый столбец интервалов использует ресемплирование вопросов, второй — групп вопросов по первому наиболее релевантному документу. В каждом случае 2 000 повторов.')
  t.header('Разница','По вопросам','По группам','Лучше / ничья / хуже')
  for prefix,original,new in (('M','mini','e5'),('E','e5','mini')):
   for name,k in [('новый гибрид',new+'_hybrid'),('прежний гибрид',original+'_hybrid'),('BM25','bm'),('лексический L','lex_L'),
                 ('лексический P','lex_projection'),('Роккио',original+'_rocchio')]:
    row=p[original+'_projection',k]
    t.row(prefix+' · P минус '+name,paired(row),paired(row,True),'/'.join(row[q] for q in ('wins','ties','losses')))
  t.p()
  t.header('Прежняя модель','L минус P','L минус лексический L','F минус равная смесь','F минус обратная адаптация')
  for prefix,old in (('M','mini'),('E','e5')):
   t.row(prefix,paired(p[old+'_L',old+'_projection']),paired(p[old+'_L','lex_L']),
         paired(p[old+'_F',old+'_half']),paired(p[old+'_F',old+'_opposite']))
  t.p()
  t.p('Для вывода о сохранении качества в пределах одного пункта нижняя граница сравнения с новым гибридом должна быть строго выше −1,00. Преимущество над контролем требует границы выше 0. Частные сравнения не корректировались за множественный поиск по всем дополнительным методам.')
  t.p(f'[Полные цифры](reserve/{task}_summary.csv), [интервалы](reserve/{task}_pairs.csv), [подгруппы](reserve/{task}_strata.csv), [проверка](reserve/{task}_audit.json).')
 t.write('REPLICATION.md')
if __name__=='__main__':primary()
