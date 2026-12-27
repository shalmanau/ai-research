"""Report direct compact-table comparisons with a tuned neural-free lexical control."""
from reserve_tables import ROOT,get,label,SPLITS,pct,Table
from tables import interval
def write():
 t=Table()
 t.p('# Нужен ли файл при наличии лексической псевдообратной связи')
 t.p('Дополнительное сравнение после известных общих результатов сжатия, по [протоколу](LEXICAL_PROTOCOL.md). Повторно используем те же 3 500 вопросов. Все методы возвращают пустую выдачу, если не встречают ни одного известного слова. Результаты прямого поиска по компактному файлу вычислены программой [Service](retired_search.py). Все численные результаты приведены для реального формата с масштабами и заголовком.')
 t.p('Фиксированное расширение берёт по первым десяти статьям BM25 десять дополнительных терминов и смешивает их с исходными словами поровну. Для усиленного варианта по 96 отдельным обучающим вопросам подбирались четыре параметра. М означает MiniLM, E означает E5. Таблицы подготовлены до отключения моделей. Вызовов нейросетей при ранжировании нет.')
 t.header('Материал','Статей','Взвешивание','Терминов','Доля расширения','nDCG на 96 вопросах')
 for task in ('nfcorpus','scifact'):
  best=max(get(task,'lexical_training'),key=lambda r:float(r['ndcg']))
  t.row(task,best['articles'],best['weighting'],best['terms'],pct(best['alpha'])+'%',pct(best['ndcg']))
 t.p()
 allkeys=('bm','rm3','tuned','mini_direct','mini_principal_4','e5_direct','e5_principal_4')
 titles=('BM25','Фиксированное','Подобранное','M 16 Б','M 64 Б','E 16 Б','E 64 Б')
 def data(task,part):
  return {r['method']:r for r in get(task,'lexical_summary') if r['split']==part}
 def compare(task,part):
  return {(r['a'],r['b']):r for r in get(task,'lexical_pairs') if r['split']==part}
 for key,metric in (('ndcg','nDCG@10, %'),('recall','Полнота при 100, %'),('mrr','MRR@10, %'),('cpu_median_ms','Время на вопрос, мс¹')):
  t.header(metric,*titles)
  for task,part in SPLITS:
   row=data(task,part)
   display=lambda x:pct(x) if key!='cpu_median_ms' else f'{float(x):.2f}'.replace('.',',')
   t.row(label(task,part),*(display(row[q][key]) for q in allkeys))
  t.p()
 t.p('¹ После прогрева измерено время одного прохода на одном потоке CPU. Методы и запросы чередовались в случайном порядке. В каждом вызове выполнялся полный поиск и сортировка. В таблице приведены медианы процессорного времени по вопросам. Это отдельный замер, не совпадающий с [сравнением на 128 вопросах](SPEED.md).')
 part='train';task='nfcorpus'
 paired=compare(task,part)
 t.p('## Насколько различаются результаты на 2 469 вопросах NFCorpus')
 t.p('Разность в процентных пунктах. 95% интервалы получены в 2 000 парных выборках вопросов с возвращением. Два правых столбца касаются сравнения с подобранным расширением.')
 t.header('Компактный способ','nDCG минус фиксированное','nDCG минус подобранное','Полнота','MRR')
 for k,n in zip(allkeys[3:],titles[3:]):
  comp=lambda q,j:interval(paired[k,q],j,j+'_lo',j+'_hi')
  t.row(n,comp('rm3','ndcg'),comp('tuned','ndcg'),comp('tuned','recall'),comp('tuned','mrr'))
 t.p()
 winners=[n for k,n in zip(allkeys[3:],titles[3:]) if all(float(paired[k,r]['ndcg_lo'])>0 for r in ('rm3','tuned'))]
 t.p('Положительный нижний предел nDCG@10 относительно обоих полнотекстовых контролей '+('получен для '+', '.join(winners) if winners else 'не получен ни для одного из вариантов')+'. Сравнения при выборе варианта после просмотра других результатов являются разведочными.')
 t.header('Материал','Режим','Добавка в файле, байт','Массивы после запуска, байт²')
 for task in ('nfcorpus','scifact'):
  for q,n in [('tuned','Расширение'),('mini_direct','Спектр 64 × 2'),('mini_principal_4','Спектр 128 × 4')]:
   row=data(task,'train')[q];t.row(task,n,row['extra_file'],row['extra_runtime'])
 t.p()
 t.p('² У всех методов дополнительно есть корпус, словарь и разреженный обратный индекс BM25. Для полнотекстового расширения заранее рассчитаны нормированные частоты в статьях. По ним указан размер массивов разреженной матрицы в памяти. Её можно восстановить по текстам. Для спектральных методов дан размер декодированных коэффициентов FP32. Файл придётся передать, если исходные векторы отсутствуют.')
 for task in ('nfcorpus','scifact'):
  t.p(f'{task} · [подбор](reserve/{task}_lexical_training.csv) · [метрики](reserve/{task}_lexical_summary.csv) · [парные сравнения](reserve/{task}_lexical_pairs.csv) · [сверка со старыми рангами](reserve/{task}_lexical_audit.csv).')
 t.write('LEXICAL.md')
if __name__=='__main__':write()
