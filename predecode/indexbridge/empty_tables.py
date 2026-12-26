"""Generate abstention sensitivity tables from the committed scores."""
from tables import Table,read,pct,diff,interval
from reserve_tables import ROOT
def write():
 t=Table()
 title={'test':'Исходный тест','dev':'Проверка dev','train':'Остаток train'}
 t.p('# Если в вопросе нет знакомых слов')
 t.p('По [протоколу](EMPTY_PROTOCOL.md) проверяем чувствительность вывода к вопросам, для которых все документы получают нулевой BM25. В численной оценке тогда возвращается начало файла, а автономная программа возвращает пустой ответ. В SciFact все вопросы имели хотя бы одно знакомое слово. В NFCorpus таких гарантий нет.')
 counts=[r for r in read(ROOT/'empty_coverage.csv') if r['task']=='nfcorpus']
 t.header('Материал','Вопросов','Нет слов','Из них есть четвёрки символов','Нет ни слов, ни четвёрок')
 for r in counts:
  t.row(title[r['split']],r['n'],r['empty'],r['recovered_char4'],int(r['empty'])-int(r['recovered_char4']))
 scores={(r['split'],r['old'],r['mode'],r['method']):r for r in read(ROOT/'empty_summary.csv') if r['task']=='nfcorpus'}
 pairs={(r['split'],r['old'],r['mode'],r['method'],r['control']):r for r in read(ROOT/'empty_pairs.csv') if r['task']=='nfcorpus'}
 t.p()
 t.p('В таблице ниже приведён nDCG@10 в процентах. Для варианта с пустым ответом запрос включается с нулевой оценкой. В варианте с четвёрками символов они используются только при полном отсутствии слов. Вариант «есть слова» исключает вопросы без совпадений, поэтому его нельзя сравнивать с остальными столбцами как улучшение модели. M означает MiniLM, E означает E5.')
 t.header('Материал и старый индекс','Стабильный порядок','Пустой ответ','По четвёркам','Есть слова','Пустой ответ минус новый гибрид, п.п.')
 for part in ('train','dev','test'):
  for old in ('mini','e5'):
   tag=title[part]+' '+('M' if old=='mini' else 'E')
   t.row(tag,*(pct(scores[part,old,mode,'projection']['ndcg']) for mode in ('stable','abstain','char4','in_vocab')),
         interval(pairs[part,old,'abstain','projection','updated'],'ndcg'))
 t.p()
 t.p('## Фактическое поведение с 4-битным кодом')
 t.p('Полнота среди первых 100 особенно чувствительна к возврату случайных документов при нулевых баллах. Для компактного спектрального файла ниже показана замена случайной выдачи на пустой ответ без исключения вопросов.')
 t.header('Материал и старый индекс','nDCG@10','MRR@10','Полнота в измерении','Полнота при пустой выдаче')
 for part in ('train','dev'):
  for old in ('mini','e5'):
   tag=title[part]+' '+('M' if old=='mini' else 'E')
   a=scores[part,old,'abstain','principal_4']
   t.row(tag,pct(a['ndcg']),pct(a['mrr']),pct(scores[part,old,'stable','principal_4']['recall']),pct(a['recall']))
 t.p()
 t.p('Четырёхсимвольный контроль требует дополнительной текстовой обработки и не встроен в прежнюю программу. [Состав выборок](reserve/empty_coverage.csv), [все метрики](reserve/empty_summary.csv), [парные интервалы](reserve/empty_pairs.csv), [затраты на дополнительную проверку](reserve/empty_cost.csv).')
 t.write('EMPTY.md')
if __name__=='__main__':write()
