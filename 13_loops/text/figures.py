from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
ink='#16324b'
sea='#007a68'
rust='#c7552d'
plum='#645097'
gray='#62788b'

def base(ax):
    ax.set_xlabel('Сколько проходов завершено до обмена')
    ax.set_xticks(range(13))
    ax.set_xlim(-.15,12.15)
    ax.grid(axis='y',color='#d9e3e7')
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#a0b6c1')

def draw(acc,phi):
    with plt.rc_context({'font.size':10,'font.family':'DejaVu Sans','axes.labelcolor':ink,
        'axes.titleweight':'bold','text.color':ink,'xtick.color':ink,'ytick.color':ink}):
        f,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
        s=acc.loc[acc.group=='all'].set_index('step')
        p=phi.groupby('step')[['subject_phi','mask_phi','other_phi']].mean()
        left,right=axes
        for ax in axes:base(ax)
        left.set_title('Заменили состояние в позиции пропуска',pad=14)
        left.set_ylabel('Правильный выбор между is и are, %')
        left.set_ylim(-3,105)
        left.axhline(50,color=gray,ls=':',lw=1)
        left.plot(s.index,s['clean'],color=gray,lw=2,ls='--',label='Без обмена')
        left.plot(s.index,s['same_mask'],color=sea,lw=1.6,marker='o',ms=4,mfc='white',label='Донор того же числа')
        left.plot(s.index,s['mask'],color=rust,lw=2,marker='o',ms=4,label='Донор другого числа')
        left.legend(frameon=True,fontsize=9,loc='lower left',framealpha=.9)
        right.set_title('От каких позиций зависит ответ',pad=14)
        right.set_ylabel('Средний вклад в разность оценок are и is')
        right.axhline(0,color=gray,lw=1)
        for key,label,c,m in [('subject_phi','Подлежащее',sea,'s'),('mask_phi','Пропуск',rust,'o'),('other_phi','Остальные позиции',plum,'^')]:
            right.plot(p.index,p[key],label=label,color=c,marker=m,ms=4,lw=2)
        right.legend(fontsize=9,framealpha=.9)
        f.savefig(ROOT/'exchange.png',dpi=180)
        plt.close(f)

def diagnostic(acc,detect):
    with plt.rc_context({'font.size':10,'font.family':'DejaVu Sans','axes.labelcolor':ink,
        'axes.titleweight':'bold','text.color':ink,'xtick.color':ink,'ytick.color':ink}):
        f,axes=plt.subplots(1,2,figsize=(11,4.35),layout='constrained')
        s=acc.loc[acc.group=='all'].set_index('step')
        p=detect.set_index('step')*100
        for ax in axes:
            base(ax)
            ax.set_ylim(-3,105)
            ax.set_ylabel('Доля примеров, %')
        left,right=axes
        left.set_title('Внешняя проверка согласованности',pad=14)
        for key,label,c,m in [('swap_flag','Заменили число',rust,'o'),('same_flag','Изменили слово, оставили число',plum,'s'),('clean_flag','Ничего не меняли',sea,'^')]:
            left.plot(p.index,p[key],label=label,color=c,marker=m,ms=5,lw=1.8,mfc='white')
        left.set_ylabel('Обнаружено несовпадение числа, %')
        left.legend(frameon=True,fontsize=9,loc='best',framealpha=.9)
        right.set_title('Можно ли прочитать число заранее?',pad=14)
        right.axhline(50,color=gray,ls=':',lw=1)
        right.plot(p.index,p['mask_acc'],color=sea,lw=2,marker='o',ms=4,label='Декодер угадал число по пропуску')
        right.plot(s.index,s['mask'],color=rust,lw=2,marker='s',ms=4,label='ALBERT верно ответила после подмены')
        right.legend(fontsize=9,loc='lower left',framealpha=.9)
        f.savefig(ROOT/'detection.png',dpi=180)
        plt.close(f)
