"""Rebuild and execute the complete study notebook."""
import nbformat as nb
from nbclient import NotebookClient
from pathlib import Path
p=Path(__file__).parent
n=nb.v4.new_notebook(metadata={"kernelspec":{"name":"python3","language":"python","display_name":"Python 3"}})
def md(s): n.cells.append(nb.v4.new_markdown_cell(s))
def py(s): n.cells.append(nb.v4.new_code_cell(s))
md("""# 04 · Искусственный сон и скрытая память о цифрах

**Что восстанавливают сны сети — различение старых цифр или доступ к ним?**
Проверяем замороженные веса после двух последовательных задач. Образы получаем градиентным спуском по пикселям, без повторного доступа к данным. Сопоставляем ответ среди всех десяти цифр и ответ внутри известной группы из пяти.

Ниже — полный запуск на CPU. Рядом с блокнотом нужны `experiment.py`, `followup.py` и `analysis_sleep.py`. Без запуска можно изучать сохранённые таблицы и рисунки. Полный текст и ссылки на работы — в [отчёте](REPORT.md).

""" + (p/'PROTOCOL.md').read_text().replace('# План','## План'))
py('''from experiment import run, data
from IPython.display import display, Image
import torch, numpy as np, pandas as pd, sklearn, platform
print(platform.python_version(), torch.__version__, np.__version__, pd.__version__, sklearn.__version__)
for part, (x, y) in zip(["Обучение", "Калибровка", "Тест"], data()):
    print(part, len(x), "по цифрам", y.bincount().tolist())''')
md("""## Модель и генераторы

Каждая траектория содержит 24 эпохи обучения на A и до 24 на B. В точках 1, 6 и 24 копируем модель. У каждой копии своя ветка сна, которая не меняет остальную траекторию. Полная и групповая конкуренция используют один и тот же стартовый шум размером 320 × 64. Оптимизируем пиксели 64 шага. Для вариантов с повтором делаем 40 шагов на полученной партии. Код функции `conditions` отделяет режим сна от дополнительных контролей с доступом к данным.""")
py('''import inspect
from experiment import dream, conditions
print(inspect.getsource(dream))
print(inspect.getsource(conditions))''')
md("""## Обучение и тестирование

Ячейка заново создаёт `runs.csv`, `probes.csv`, `samples.npz`. Если нужны только готовые результаты, замените вызов `run()` на чтение этих файлов с помощью `pd.read_csv` и `np.load`.""")
py('''results, probes, samples = run()
print("Строк с результатами", len(results), "проверок снов", len(probes))''')
md("""## Проверка метрик и расчёт интервалов

`balanced` — средняя точность по задачам при выборе среди 10 цифр, `A` и `B` — её составляющие. `within_A` и `within_B` — выбор из пяти цифр с подсказкой группы. Для `calibrated` отдельно для каждого метода подбираем по размеченной валидационной выборке один сдвиг выходов A. У модели с одним сдвигом не должно измениться качество внутри группы.

Бутстреп проводится по 16 разбиениям классов, 10 000 выборок с возвращением. Интервалы показывают чувствительность к выбору задачи на фиксированном наборе объектов. Эпохи 1, 6 и 24 — зависимые срезы одних траекторий.""")
py('''from analysis_sleep import summaries, plot, LABELS
print(LABELS)
paired = results.query("dose > 0").pivot(index=["split","reverse","seed","dose"],columns="method",values="within_A")
assert len(paired) == 192 and not paired.isna().any().any()
assert np.allclose(paired["no_sleep"],paired["offset"])
main, check, diff = summaries(results,probes)
plot(results,main,check,samples)
display(main.round(2))
display(Image(filename="time.png",width=980))''')
md("""## Гипотезы в основной точке

Каждый контраст — групповой сон минус указанный контроль. `delta` выражена в процентных пунктах. `low` и `high` — границы описательного 95% интервала. `wins` считает разбиения с положительной средней разностью.""")
py('''display(diff.query("dose == 6 and metric in ['balanced','within_A','calibrated']").round(2))
display(Image(filename="recovery.png",width=975))''')
md("""Направление всех трёх гипотез поддержано в основной точке. Для группового сна точность по двум задачам выше на 11,96 п.п. по сравнению с отсутствием сна. Внутри A прирост 3,01 п.п., внутри B потеря 5,76 п.п. После диагностической калибровки общая разница около нуля. На первой эпохе групповой сон даже ухудшил результат. На 6-й эпохе случайный шум без оптимизации оказался сильнее снов.""")
md("""## Насколько узнаваемы синтетические образы?

Берём другой классификатор с тем же строением, обученный сразу на 10 цифрах с независимой инициализацией. Он не участвует в генерации. `probe_A` и `probe_B` — доли совпадения его предсказаний с целью синтеза, в %. На рисунке первый образ для каждой цифры из первого разбиения, исходного порядка, первой инициализации и шестой эпохи.""")
py('''display(check.round(2))
display(Image(filename="dreams.png",width=900))''')
md("""При полной конкуренции образов после 6 эпох проверочная сеть узнаёт больше цифр обеих групп. Перенос этого преимущества на качество после сна не наблюдается. Совпадение предсказаний двух моделей не гарантирует, что человек увидит цифру.

"""+(p/'FOLLOWUP.md').read_text().replace('# Дополнительная','## Дополнительная'))
py('''from followup import compare
from analysis_sleep import extra_analysis
extra = compare()
assert set(extra.old_digits).isdisjoint(set(results.old_digits))
stats, contrasts = extra_analysis(extra)
display(stats.round(2))
display(contrasts.loc[contrasts.metric == 'balanced'].round(2))
display(Image(filename="extra.png",width=935))''')
md('## Выводы дополнительного опыта\n\nНа других делениях тех же цифр вновь наблюдаем смену лидера. После шести эпох обучение только выходного слоя на шуме с равномерным распределением целей достигает 71,50%, обычный шум с произвольными метками — 63,87%, групповой сон — 54,90%. Одно и то же серое поле даёт 65,49%. После 24 эпох групповой сон опережает эти контроли с результатом 71,34%.\n\nВ таблице `head` — обучение только выхода на шуме с равномерной целью, `bias` — только его смещений, `full` — всей сети, `constant` — всей сети на сером поле с такой же целью. `noise` сохраняет произвольные метки исходного контроля.\n\n**Ограничение.** Результат условен для одной архитектуры и одного разбиения объектов. Следующая проверка — сопоставить величину изменения выходов при разных способах дообучения и перенести протокол на другие изображения. Гипотеза об извлечении сохранившихся знаний совместима с эффектом, но прирост на тесте сам по себе не доказывает, что знания восстановились в прежней форме.\n\n[Отчёт и научные источники](REPORT.md)')
from hashlib import sha256
prior = {i:sha256(i.read_bytes()).hexdigest() for i in p.glob('*.csv')}
NotebookClient(n,timeout=1200,kernel_name="python3").execute()
nb.write(n,p/"study.ipynb")
print("Changed CSV: ",[i.name for i,v in prior.items() if sha256(i.read_bytes()).hexdigest()!=v])
