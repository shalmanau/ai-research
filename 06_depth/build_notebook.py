import nbformat as nb
from nbclient import NotebookClient
from pathlib import Path
import os

os.chdir(Path(__file__).parent)
def write_and_execute():
    code=nb.v4.new_code_cell
    md=nb.v4.new_markdown_cell
    nbk=nb.v4.new_notebook(metadata={'kernelspec':{'name':'python3','display_name':'Python 3', 'language':'python'}})
    nbk.cells=[
        md('''# 06 · Кому стоит думать дольше?
**Пилот по управлению глубиной.** Проверяем, отличает ли сеть нехватку вычислений от отсутствия доступных данных. На маленькой направленной цепочке известна дистанция, которую должен пройти сигнал. На реальных цифрах проверяем границы переноса идеи.

Гипотезы и подробный разбор приведены в [REPORT.md](REPORT.md). Все вычисления выполняются на CPU. Откройте блокнот из папки с двумя модулями. Установите зависимости из файла requirements.txt. Повторный запуск перезапишет локальные CSV и PNG.'''),
        md('''### 1. Обучение и независимая оценка
Сеть видит локальную подсказку и маркер доступности дальнего сигнала. В одном режиме точность подсказки одинакова (70%), в другом она хуже как раз там, где продолжать бессмысленно (60% против 80%). Для первого режима дополнительно инвертируем только маркер без переобучения. Цифры загружаются из scikit-learn без сети. Значение `RETRAIN = True` повторяет все 50 обучений, False открывает приложенные данные.'''),
        code("""from experiment import run, ROOT, pd
from IPython.display import display, Image
RETRAIN = True
raw = run() if RETRAIN else pd.read_csv(ROOT / 'results.csv')
print(raw.shape)
display(raw.iloc[:14].round(4))"""),
        md('''### 2. Сравнение при едином бюджете
Сети назначают разным примерам от нуля до восьми шагов при фиксированной квоте активных примеров на каждом шаге. Перемешивание глубин оценено точно по всем возможным назначениям в среднем. Контроллер видит лишь уже вычисленные состояния. Прогон полной глубины нужен для контроля и для обучения регрессии на отдельной калибровочной выборке.'''),
        code("""from analyze import summarize, figures
summary, paired = summarize(raw)
display(summary.query('width != 24 and policy in ["fixed_0", "fixed_mix", "gain_state", "uncertainty", "gain_score", "cue", "fixed_8"]').round(4))
display(paired.round(3))"""),
        md('''### 3. Что происходит с распределением шагов?
На первом рисунке сравниваем точность по 10 запускам. На втором видим, кому достались вычисления, и исследуем обмен ширины на глубину. Усы обозначают стандартное отклонение между запусками.'''),
        code("""figures(raw)
for file in ['routing.png', 'cost.png']:
    display(Image(filename=str(ROOT/file), width=1050))"""),
        md('''### 4. Интерпретация
На цепочке оценка будущего выигрыша из скрытого состояния выгодна, пока маркер доступности честен. Инверсия маркера служит проверкой механизма. Важно сопоставить результат с очень простым правилом по маркеру. Подсчёт линейных операций исключает сортировки и задержки памяти. Выводы для реальных цифр и ограничения переноса уточнены в [отчёте](REPORT.md).''')
    ]
    try:
        NotebookClient(nbk,timeout=900,kernel_name='python3',record_timing=False).execute()
    finally:
        nb.write(nbk,'study.ipynb')

if __name__=='__main__':
    write_and_execute()
