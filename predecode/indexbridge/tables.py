"""Generate read-only tables from the released per-query comparisons."""
import csv
from pathlib import Path
from statistics import mean
CASES=(('scifact','mini'),('scifact','e5'),('nfcorpus','mini'),('nfcorpus','e5'))
LIMITS=(256,64)
class Table:
 def __init__(self):self.body=[]
 def p(self,text=''):self.body.append(text+'\n')
 def header(self,*titles):
  self.body.extend(['| '+' | '.join(titles)+' |','| --- |'+' ---: |'*(len(titles)-1)])
 def row(self,*cells):
  self.body.append('| '+' | '.join(map(str,cells))+' |')
 def write(self,path):Path(path).write_text('\n'.join(self.body)+'\n')

def read(path):
 with Path(path).open() as f:return list(csv.DictReader(f))

def pct(x,dec=2):
 return f'{100*float(x):.{dec}f}'.replace('.',',').replace('-','−')

def diff(v):
 x=100*float(v)
 return f'{x:+.2f}'.replace('.',',').replace('-','−')

def interval(row,k='delta_ndcg',l='lo',h='hi'):
 return f"{diff(row[k])} [{diff(row[l])}, {diff(row[h])}]".replace('],',']').replace(', +',' … +').replace(', −',' … −')

def case(task,old):
 label='SciFact' if task=='scifact' else 'NFCorpus'
 return label+' '+('M → E' if old=='mini' else 'E → M')

def scores(limit):
 folder=Path(f'results/n{limit}')
 agg={(r['task'],r['old'],r['group'],r['method']):r for r in read(folder/'summary.csv')}
 pair={(r['task'],r['old'],r['group'],r['method'],r['reference']):r for r in read(folder/'paired.csv')}
 return agg,pair

def primary():
 t=Table()
 t.p('# Проверка переноса запроса между сервисами')
 t.p('Все nDCG@10 приведены в процентах. Разность в процентных пунктах. M означает all-MiniLM-L6-v2, E означает multilingual-e5-small. Стрелка идёт от недоступного прежнего сервиса к новому. Разметка BEIR, SciFact включает 300 тестовых запросов, NFCorpus — 323. Порядок документов и запросов не менялся.')
 t.p('**Основная гипотеза отклонена.** При цене около 10% документов мы не подтвердили сохранение качества относительно полного обновления в пределах одного пункта. Просадка зависит от направления переноса. Соседние строки — повторные оценки одних и тех же вопросов. Сравнение двух лимитов длины не создаёт независимых повторов.')
 t.p('В [протоколе](PROTOCOL.md) записана формула. Сначала подбирается запрос к прежнему индексу, повторяющий выдачу BM25. Затем его корректируют по точным оценкам нового сервиса на оплаченной части документов. В основном гибриде прибавляем стандартизованные баллы BM25. Тот же приём применён к полному обновлению и всем перечисленным ниже плотным контролям.')
 for limit in LIMITS:
  agg,pair=scores(limit)
  t.p(f'## До {limit} токенов на текст')
  t.p('Три случайные выборки по 10% с фиксированными начальными числами 444091, 444092 и 444093. После усреднения по выборкам для каждого запроса выполнены 2 000 парных повторов бутстрепа по запросам. Интервал покрывает 95% распределения повторов при фиксированных моделях и документах. В колонке «Разница» знак плюс в пользу проверяемого переноса.')
  t.header('Переход','BM25','Старый сервис','Полная замена','Перенос','Разница и интервал','Полнота переноса / замены при 100')
  for ds,old in CASES:
   get=lambda k:agg[ds,old,'u10',k]
   a=get('posterior+bm');b=get('update+bm')
   p=pair[ds,old,'u10','posterior+bm','update+bm']
   t.row(case(ds,old),*(pct(get(k)['ndcg']) for k in ('bm25','old+bm','update+bm','posterior+bm')),interval(p),
         pct(a['recall'])+' / '+pct(b['recall']))
  t.p()
  t.p('Для оценки не меньшего качества нижняя граница должна быть строго больше −1,00. На границе для NFCorpus M → E точное значение до четырёх знаков равно '+pct(pair['nfcorpus','mini','u10','posterior+bm','update+bm']['lo'],4)+' пункта.')
  t.p('### Контроли с тем же BM25')
  t.p('«Проекция» не вызывает ни одну модель. «Из пар» обучается только по точным ответам на подвыборке. «Сумма» сначала складывает стандартизованные проекцию и прогноз из пар, затем стандартизует эту сумму для смешивания с BM25. «Перемешаны» обрывает связь купленных и старых векторов. ERA и HV используют местные реализации опубликованных целей согласно [зафиксированным настройкам](NEURAL_PROTOCOL.md).')
  t.header('Переход','Перенос','Проекция','Из пар','Сумма','Перемешаны','Роккио','ERA','HV')
  for ds,old in CASES:
   def sel(k):
    z=agg.get((ds,old,'u10',k))
    if z:return pct(z['ndcg'])
    z=agg.get((ds,old,'first',k))
    return pct(z['ndcg'])+'¹' if z else '—'
   t.row(case(ds,old),*(sel(k+'+bm') for k in ('posterior','prior','ridge_score','sum','shuffled','rocchio','era','hv')))
  t.p()
  deep=('prior+bm','ridge_score+bm','sum+bm','era+bm','hv+bm')
  if all((d,m,'u10','posterior+bm',z) in pair for d,m in CASES for z in deep):
   t.p('Разность переноса и каждого контроля в процентных пунктах. Интервалы получены повторной выборкой вопросов после усреднения по трём разбиениям. Знак плюс соответствует преимуществу переноса.')
   t.header('Переход','Минус проекция','Минус из пар','Минус сумма','Минус ERA','Минус HV')
   for d,m in CASES:
    t.row(case(d,m),*(interval(pair[d,m,'u10','posterior+bm',z]) for z in deep))
   t.p()
  else:t.p('Знак ¹ применим к единственной первой подвыборке. Прочерк означает отсутствие сравнения.')
  t.p('### Стоимость и изменение бюджета')
  t.p('Все оценки ниже относятся к тому же правилу переноса с фиксированными коэффициентами. FPS выбирает каждый следующий документ по максимальному расстоянию до уже выбранных в прежнем пространстве. Случайные 2% и 20% вложены в основную выборку или содержат её. Диапазон токенов относится только к документам. Запрос к новому сервису оплачивается в любом варианте с переносом.')
  t.header('Переход','Доля оплаченных токенов','2%','10%','20%','10% FPS','Минимум…максимум при 10%')
  for ds,old in CASES:
   paid=[float(r['token_ratio']) for r in read(Path(f'results/n{limit}/{ds}_cost.csv')) if r['old']==old and r['view'].startswith('u10')]
   z=agg[ds,old,'u10','posterior+bm']
   t.row(case(ds,old),pct(min(paid))+'…'+pct(max(paid)),*(pct(agg[ds,old,g,'posterior+bm']['ndcg']) for g in ('u02','u10','u20','fps10')),
         pct(z['seed_ndcg_min'])+'…'+pct(z['seed_ndcg_max']))
  t.p()
  t.p('### Запросы без очевидной утечки между настройкой и проверкой')
  t.p('Для каждой выборки дополнительно исключены тестовые запросы с оплатой релевантного документа или его точного нормализованного повтора, с любыми повторами релевантных документов в коллекции, с пересечением по релевантным документам с настройкой и с совпадением текста запроса и заголовка релевантного документа. Точное правило находится в [программе проверки](coverage_audit.py). Эти подмножества меняются от выборки к выборке, в таблице средние по каждой из трёх выборок. Главная оценка выше использует полный тест.')
  cov=read(f'results/n{limit}/coverage.csv');st=read(f'results/n{limit}/strata.csv')
  t.header('Переход','Оставлено, мин…макс','BM25','Полная замена','Перенос','Проекция','Сумма')
  for ds,old in CASES:
   match=lambda r:r['task']==ds and r['old']==old and r['view'].startswith('u10')
   ns=[int(r['strict']) for r in cov if match(r)]
   def avg(k):
    xs=[float(r['ndcg']) for r in st if match(r) and r['stratum']=='strict' and r['method']==k]
    return pct(mean(xs)) if xs else '—'
   t.row(case(ds,old),f'{min(ns)}…{max(ns)}',*(avg(k) for k in ('bm25','update+bm','posterior+bm','prior+bm','sum+bm')))
  t.p()
  t.p('### Подбор по 96 тренировочным вопросам')
  t.p('Коэффициенты выбираются по обучающей части отдельно для каждого метода. Сетка и число перебираемых вариантов отличаются. В гибкой сумме доступны любые неотрицательные веса трёх исходных баллов с шагом 0,1 и суммой 1.')
  t.header('Переход','Полная замена','Перенос','Гибкая сумма','Проекция','Перенос минус замена и интервал')
  for ds,old in CASES:
   p=pair[ds,old,'u10','posterior+tuned','update+tuned']
   t.row(case(ds,old),*(pct(agg[ds,old,'u10',k+'+tuned']['ndcg']) for k in ('update','posterior','sum','prior')),interval(p))
  t.p()
  t.p(f'Полные [метрики](results/n{limit}/summary.csv), [интервалы](results/n{limit}/paired.csv), [разбиение запросов](results/n{limit}/coverage.csv), [индивидуальные оценки](results/n{limit}/query.csv), [график](results/n{limit}/overview.svg).')
 t.p('## Что меняется при переходе между корпусами')
 t.p('При лимите в 256 токенов на SciFact покупка 10% новых векторов и коррекция запроса повышает nDCG@10 относительно проекции без вызова моделей в обе стороны. На NFCorpus в обоих направлениях тот же шаг снижает метрику. Парные интервалы в сравнении с проекцией не включают ноль ни в одном из этих четырёх случаев. Знак преимущества меняется вместе с корпусом. Эти данные не объясняют причину различия и не дают правила выбора до наблюдения результатов.')
 t.p('В сравнении с локальной реализацией ERA преимущества не видно в обоих направлениях SciFact. На NFCorpus перенос заметно выше ERA, но уступает простому сложению стандартизованных оценок. Улучшение относительно одной нейросетевой цели само по себе не подтверждает пользу переноса.')
 import json
 info=[json.loads(f.read_text()) for f in Path('results').glob('n*/?*corpus_audit.json')]
 info+=[json.loads(f.read_text()) for f in Path('results').glob('n*/scifact_audit.json')]
 if len(info)==4:
  t.p(f"Численное воспроизведение охватывает {sum(r['score_rows'] for r in info)} наборов первых десяти позиций по разным методам и запускам. В {sum(r['fp64_rank_replays'] for r in info)} проверках заново вычислены исходные оценки в FP64. Максимальное расхождение {max(r['max_rank_gap'] for r in info):.3g}. Это повторяющиеся расчёты на 623 вопросах.")
 t.write('MIGRATION.md')
if __name__=='__main__':primary()
