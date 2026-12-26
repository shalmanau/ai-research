"""Descriptive decomposition of the order experiment after observing the main outcomes."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,json,csv,sys,itertools
import numpy as np
OUT=Path('results/ring')
SOURCE=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../data/phase')
SEEDS=(173,821,1901)
NAMES=list(itertools.combinations_with_replacement(range(5),2))

def save(rows,name):
    with (OUT/name).open('w') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def scores(split):
    arrays=[]
    for seed in SEEDS:
        with np.load(SOURCE/f'phase-s{seed}.npz') as raw:
            docs=raw[split+'_docs']
            y=np.stack([raw[f'old6-1000_{split}_z{a}{b}'] for a,b in NAMES],axis=1).astype(float)
            y[:,:,0]*=100
            if split=='pg':y=np.stack([y[docs==j].mean(0) for j in np.unique(docs)])
            arrays.append(y)
    return np.stack(arrays)

def decomposition(v):
    center=v-v.mean()
    total=np.square(center).sum()
    def fraction(index):
        group=np.asarray([ab[index] for ab in NAMES])
        return sum((group==j).sum()*center[group==j].mean()**2 for j in range(5))/total
    # A balanced factorial submatrix: first zero in 0,1,2 and second in 2,3,4.
    A=np.array([[v[NAMES.index((i,j))] for j in (2,3,4)] for i in (0,1,2)])
    a=(A.mean(1)-A.mean())[:,None];b=(A.mean(0)-A.mean())[None]
    cross=A-A.mean()-a-b
    rel=np.array([3*np.square(a).sum(),3*np.square(b).sum(),np.square(cross).sum()])/np.square(A-A.mean()).sum()
    assert np.isclose(rel.sum(),1)
    groups=[[v[i] for i,(a,b) in enumerate(NAMES) if min(a,2)==j] for j in range(3)]
    return dict(first_fraction=fraction(0),last_fraction=fraction(1),
                balanced_first=rel[0],balanced_last=rel[1],balanced_interaction=rel[2],
                group0=np.mean(groups[0]),group1=np.mean(groups[1]),group2plus=np.mean(groups[2]))

def analyze():
    dec=[];pairs=[]
    for split in ('pg','wiki'):
        x=scores(split)
        for tag,z in list(zip(SEEDS,x))+[('mean',x.mean(0))]:
            for j,name in enumerate(('acc','bpb')):
                parts=decomposition(z[:,:,j].mean(0))
                row=dict(split=split,seed=tag,metric=name,**parts)
                dec.append(row)
                if tag=='mean':print(row)
        rng=np.random.default_rng(37588)
        n=x.shape[1]
        weights=rng.multinomial(n,np.full(n,1/n),size=10000)/n
        for a,b in (('44','00'),('24','04'),('14','04'),('24','14'),('34','24'),('44','34'),
                    ('04','00'),('14','11'),('24','22'),('44','33')):
            idx=lambda key:NAMES.index((int(key[0]),int(key[1])))
            y=x[:,:,idx(a)]-x[:,:,idx(b)]
            lo,hi=np.percentile(weights@y.mean(0),[2.5,97.5],axis=0)
            row=dict(split=split,left='z'+a,right='z'+b)
            for i,name in enumerate(('acc','bpb')):
                row[name]=y[:,:,i].mean();row[name+'_lo']=lo[i];row[name+'_hi']=hi[i]
                row[name+'_positive_groups']=int((y[:,:,i].mean(0)>0).sum())
                for seed,val in zip(SEEDS,y[:,:,i].mean(1)):row[f'{name}_{seed}']=val
            pairs.append(row)
            if a+b in ('4400','1404','2414'):print(split,a,b,*(round(row[k],3) for k in ('acc','acc_lo','acc_hi')))
    save(dec,'phase_variance.csv');save(pairs,'phase_placement.csv')

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.colors import LinearSegmentedColormap
    with (SOURCE/'phase_means.csv').open() as f:
        values={(r['split'],r['label'].split('-')[0],r['route']):float(r['acc']) for r in csv.DictReader(f) if r['label'].endswith('-1000')}
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','svg.hashsalt':'byte-loop-placement',
      'axes.edgecolor':'#c6d1d9','axes.spines.top':False,'axes.spines.right':False,
      'axes.spines.left':False,'xtick.color':'#3e5264','ytick.color':'#3e5264','text.color':'#152b3e',
      'axes.labelcolor':'#3e5264','font.size':12,'axes.linewidth':1,'xtick.major.size':0,'ytick.major.size':0})
    fig=plt.figure(figsize=(14,8.2),dpi=140,facecolor='white')
    ink='#152b3e';muted='#465f73';blue='#1764b0';orange='#cb5a2a';green='#00806b';purple='#7651b5'
    fig.text(.042,.925,'Место двух повторов меняет результат',fontsize=23,fontweight='bold',color=ink)
    fig.text(.043,.865,'Один и тот же блок на каждом шаге. Во всех ячейках видны те же восемь байтов с каждой стороны.',fontsize=13.5,color=muted)
    fig.text(.043,.789,'Куда вставлены два шага без сдвига',fontsize=15.4,fontweight='bold')
    left=fig.add_axes([.096,.284,.347,.441])
    colors=LinearSegmentedColormap.from_list('position',['#f5d6b7','#eaf1f2','#a5d6d2','#006c68'])
    left.set_xlim(-.5,4.5);left.set_ylim(4.5,-.5)
    fmt=lambda v:f'{v:.2f}'.replace('.',',')
    for a,b in NAMES:
        value=values['pg','old6',f'z{a}{b}']
        left.add_patch(Rectangle((b-.5,a-.5),1,1,facecolor=colors((value-22)/42),edgecolor='white',linewidth=2))
        left.text(b,a,fmt(value),color='white' if value>60 else ink,ha='center',va='center',fontweight='bold',fontsize=13)
    left.set_xticks(range(5));left.set_yticks(range(5))
    left.tick_params(pad=6)
    left.set_xlabel('Второй повтор',labelpad=7);left.set_ylabel('Первый повтор',labelpad=6)
    left.text(-.34,3.55,'Точность на книгах, %\n6 вызовов блока',fontsize=12,color=muted,linespacing=1.5)
    fig.text(.043,.150,'0 — до первого сдвига. 1–3 — после сдвигов 1, 2, 4.',fontsize=11.4,color=muted)
    fig.text(.043,.111,'4 — после объединения двух сторон.',fontsize=11.4,color=muted)
    fig.text(.527,.789,'Знак эффекта зависит от обучения',fontsize=15.4,fontweight='bold')
    right=fig.add_axes([.577,.284,.361,.441])
    right.grid(axis='y',color='#dce3e9',linewidth=.9)
    right.tick_params(pad=7);right.set_axisbelow(True)
    right.set_xlim(-.22,1.22);right.set_ylim(47,67)
    right.set_yticks([48,52,56,60,64],['48%','52%','56%','60%','64%'])
    right.set_xticks((0,1),('4','6'))
    right.set_xlabel('Число шагов при применении',labelpad=7)
    for model,col,mark,description in (('tied4',orange,'s','Обучение на 4 шагах'),('tied6',blue,'o','Обучение на 6 шагах')):
        vals=[values['pg',model,r] for r in ('r8','z33')]
        right.plot([0,1],vals,color=col,linewidth=3,marker=mark,ms=8,label=description)
        for j,y in enumerate(vals):
            right.annotate(fmt(y)+'%',(j,y),xytext=(0,12 if y>57 else -20),textcoords='offset points',
                           ha='center',color=col,fontweight='bold')
    fig.text(.527,.150,'Обучение на 4 шагах',color=orange,fontweight='bold',fontsize=11.7)
    fig.text(.757,.150,'Обучение на 6 шагах',color=blue,fontweight='bold',fontsize=11.7)
    fig.text(.527,.111,'Оба повтора выполняются перед объединением.',fontsize=11.4,color=muted)
    fig.text(.043,.038,'PG-19, 20 книг, 81 920 целей, три инициализации. На WikiText-2 эффект справа меняется с −10,80 до +5,82 п.п.',fontsize=11.3,color=muted)
    for ext in ('svg','png'):
        fig.savefig(OUT/('depth_placement.'+ext),metadata={'Date':None} if ext=='svg' else {})

if __name__=='__main__':analyze();plot()
