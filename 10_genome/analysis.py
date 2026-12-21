"""Contrasts across paired starts, and plots used in the report."""
from experiment import dataset, adaptive, Retina, SETS, MODES, ROOT, N
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap,LinearSegmentedColormap

COLORS={'conserve':'#00796c','decay':'#3061b0','plain':'#d3623a','skip':'#a44a91',
        'dense':'#29394a','coords':'#988027'}
NAMES={'conserve':'Сохранить среднее','decay':'Ещё и ослабить отличия','plain':'Заменить состояние',
       'skip':'Прибавить изменения','dense':'Обычная сеть¹','coords':'По координатам'}
DATA={'mnist':'Рукописные цифры','fashion':'Предметы одежды'}

@torch.no_grad()
def demo_check():
    # Compute responses via a genuine small network with just one input per live leaf,
    # and compare with the vectorised grid calculation from experiment.py.
    with np.load(ROOT/'dna.npz',allow_pickle=False) as data:
        net=Retina('conserve')
        net.load_state_dict({k:torch.from_numpy(v) for k,v in data.items()})
    demo=json.loads((ROOT/'demo.json').read_text())
    _,_,test,targets=dataset('mnist')
    w,levels,counts=adaptive(net)
    x=test[5]
    assert levels.tolist()==demo['levels']
    assert targets[demo['test_ids']].tolist()==list(range(10))
    assert (x[demo['test_ids']]*255).round().int().reshape(-1,32,32).tolist()==demo['inputs']
    blocks=[]
    area=[]
    leaf_w=[]
    for d in (3,4,5):
        h=2**(5-d)
        for i in range(0,32,h):
            for j in range(0,32,h):
                if levels[i,j]==d:
                    pix=x.view(-1,32,32)[:,i:i+h,j:j+h]
                    mask=levels[i:i+h,j:j+h]
                    assert torch.all(mask==d)
                    blocks.append(pix.mean((1,2)))
                    area.append(h*h)
                    leaf_w.append(w[i*32+j])
    assert sum(area)==1024 and len(area)==demo['leaves']
    signals=torch.stack(blocks,1)*torch.tensor(area)/1024
    z=net.head(torch.nn.functional.gelu(24*(signals@torch.stack(leaf_w))+net.b))
    zfull=net(x,w)
    err=(z-zfull).abs().max().item()
    assert err<1e-3
    assert z[demo['test_ids']].argmax(1).tolist()==demo['outputs']
    print('Сенсоров',len(area),'• максимальное отклонение до softmax',f'{err:.2g}',
          '• разных ответов',int((z.argmax(1)!=zfull.argmax(1)).sum()))
    print('Истинные классы',targets[demo['test_ids']].tolist())
    print('Ответы',demo['outputs'])

def summarize(runs,trees):
    assert runs.shape[0]==2*12*6 and trees.shape[0]==2*12*12
    assert not runs.duplicated(['dataset','mode','seed']).any()
    assert not trees.duplicated(['dataset','seed','repeat']).any()
    assert runs.loc[runs['mode']!='dense','parameters'].eq(1246).all()
    assert runs.loc[runs['mode']=='dense','parameters'].eq(1210).all()
    runs=runs.copy()
    runs['drop']=runs.acc8-runs.acc32
    summary=runs.groupby(['dataset','mode']).mean().drop(columns='seed')
    summary.to_csv(ROOT/'summary.csv')
    rows=[]
    for name in SETS:
        frame=runs.query('dataset==@name')
        get=lambda mode: frame.loc[frame['mode']==mode].sort_values('seed').set_index('seed')
        c,s,d,n,p,st=map(get,['conserve','skip','decay','dense','plain','coords'])
        random=trees.query('dataset==@name').groupby('seed').accuracy.mean()
        np.testing.assert_allclose(c.random,random)
        a={
           'conserve8_minus_erased': c.acc8-c.erased8,
           'conserve8_minus_coords':c.acc8-st.acc8,
           'conserve8_minus_dense':c.acc8-n.acc8,
           'conserve32_minus_skip':c.acc32-s.acc32,
           'drop_skip_minus_conserve':s['drop']-c['drop'],
           'drop_conserve_minus_decay':c['drop']-d['drop'],
           'conserve32_minus_bilinear':c.acc32-c.bilinear32,
           'decay32_minus_bilinear':d.acc32-d.bilinear32,
           'decay32_minus_conserve32':d.acc32-c.acc32,
           'adaptive_minus_matched_random':c.local-random,
           'adaptive_minus_8':c.local-c.acc8,
           'adaptive_minus_32':c.local-c.acc32}
        for control in ['outside','inside']:
            if control in c:
                a['adaptive_minus_'+control]=c.local-c[control]
        for label,x in a.items():
            rng=np.random.default_rng(1287)
            x=x.values*100
            low,high=np.quantile(rng.choice(x,(10000,len(x))).mean(1),[.025,.975])
            rows.append(dict(dataset=name,contrast=label,pp=x.mean(),low=low,high=high,
                             wins=int((x>0).sum()),n=len(x)))
    pairs=pd.DataFrame(rows)
    pairs.to_csv(ROOT/'contrasts.csv',index=False)
    return summary,pairs

def save(fig,file):
    fig.savefig(ROOT/file,dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def draw_growth():
    data=np.load(ROOT/'demo.npz')
    arr=data['w3']
    k=int(arr.std(0).argmax())
    vmax=max(np.abs(data['w'+str(i)][:,k]).max() for i in range(6))
    cmap=LinearSegmentedColormap.from_list('weights',['#145284','#eaf1f3','#b33629'])
    fig,ax=plt.subplots(1,6,figsize=(12,3))
    fig.subplots_adjust(left=.025,right=.975,bottom=.18,top=.76,wspace=.12)
    for i,axis in enumerate(ax):
        a=data['w'+str(i)][:,k].reshape(2**i,2**i)
        axis.imshow(a,vmin=-vmax,vmax=vmax,cmap=cmap,interpolation='nearest')
        axis.set_xticks([]);axis.set_yticks([])
        if i<4:
            for j in range(1,2**i):
                axis.axhline(j-.5,color='white',lw=1)
                axis.axvline(j-.5,color='white',lw=1)
        axis.set_title(['1 клетка','4 клетки','16 клеток','64 клетки','256 клеток','1024 клетки'][i],
                       fontsize=10.4,fontweight='bold',color='#283846')
        axis.set_xlabel(['Начало','1 деление','2 деления','Обучение','После обучения','После обучения'][i],fontsize=9)
    fig.text(.5,.985,f'Как растут связи с нейроном № {k+1}',ha='center',va='top',fontsize=15,fontweight='bold')
    fig.text(.5,.02,'Синий — отрицательный вес, красный — положительный. Шкала общая для всех поколений.',ha='center',fontsize=10)
    save(fig,'growth.png')
    d=json.loads((ROOT/'demo.json').read_text())
    n=d['leaves']
    levels=data['levels']
    fig,ax=plt.subplots(1,3,figsize=(10,3.8))
    fig.subplots_adjust(left=.03,right=.97,bottom=.15,top=.84,wspace=.14)
    image=np.array(d['inputs'][3])
    ax[0].imshow(image,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    ax[0].set_title('Вход 32×32')
    ax[1].imshow(levels,cmap=ListedColormap(['#d0e7e5','#5ba895','#27496b']),vmin=3,vmax=5,interpolation='nearest')
    ax[1].set_title(f'Остановились на {n} сенсорах')
    avg=image.copy()
    for i in range(32):
        for j in range(32):
            h=2**(5-levels[i,j])
            if i%h or j%h: continue
            avg[i:i+h,j:j+h]=image[i:i+h,j:j+h].mean()
            ax[1].add_patch(Rectangle((j-.5,i-.5),h,h,fill=False,edgecolor='white',linewidth=.45))
    ax[2].imshow(avg,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    ax[2].set_title('Сигнал после усреднения')
    for axis in ax: axis.axis('off')
    fig.text(.5,.035,f'В центре каждый квадрат — один сенсор. Первая тройка из теста MNIST. Ответ сети — {d["outputs"][3]}.',ha='center',fontsize=10)
    save(fig,'tree.png')

def draw_results(runs):
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.7))
    fig.subplots_adjust(left=.08,right=.985,bottom=.34,top=.89,wspace=.17)
    for axis,name in zip(ax,SETS):
        r=runs.query('dataset==@name')
        for mode in MODES:
            z=r[r['mode']==mode][['acc8','acc16','acc32']].to_numpy()*100
            axis.errorbar([0,1,2],z.mean(0),yerr=z.std(0,ddof=1),capsize=3,
                          color=COLORS[mode],marker='o',label=NAMES[mode],
                          linewidth=2 if mode in ('conserve','decay') else 1.4,
                          ls='--' if mode in ('dense','coords') else '-')
        axis.set_title(DATA[name],fontweight='bold')
        axis.set_xticks([0,1,2],['8×8','16×16','32×32'])
        axis.set(ylim=(0,100),xlabel='Разрешение входа')
        axis.grid(axis='y',alpha=.2)
    ax[0].set_ylabel('Правильных ответов, %')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.075),ncol=3,frameon=False)
    fig.text(.5,.02,'¹ Веса обычной сети растянуты билинейно. Вертикальные отрезки — стандартные отклонения по 12 обучениям.',ha='center',fontsize=9)
    save(fig,'scores.png')
    fig,ax=plt.subplots(1,2,figsize=(10,3.9))
    fig.subplots_adjust(left=.09,right=.98,bottom=.2,top=.87,wspace=.2)
    for axis,name in zip(ax,SETS):
        r=runs.query("dataset==@name and mode=='conserve'")
        x=np.arange(len(r))
        y=(r.local-r.random).values*100
        axis.bar(x,y,color=np.where(y>0,'#087764','#ad4a30'),width=.75)
        axis.axhline(0,color='#27394b',linewidth=.9)
        axis.set_title(DATA[name],fontweight='bold')
        axis.set_xticks(x,r.seed.astype(str))
        axis.set_xlabel('Номер запуска')
        axis.grid(axis='y',alpha=.2)
    ax[0].set_ylabel('Преимущество правила, п.п.')
    save(fig,'adaptive.png')

if __name__=='__main__':
    demo_check()
    r=pd.read_csv(ROOT/'runs.csv')
    print(summarize(r,pd.read_csv(ROOT/'random_trees.csv'))[1])
    draw_growth()
    draw_results(r)
