"""Exploratory post-hoc cross-depth contrasts and position-stratified confidence intervals."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from hstart_audit import audit,write,OUT,FIELDS,S,D,sign_p,intervals
import numpy as np
def compare(data):
    windows=[(4,127),(0,127),(0,1),(1,4),(4,16),(16,32),(32,64),(64,96),(96,127)]
    rows=[]
    for phase in ('test_extra','news_extra'):
        rng=np.random.default_rng(535711 if phase=='test_extra' else 535712)
        q=data[phase];n=len(q['10_native'])
        w=rng.multinomial(n,np.full(n,1/n),size=20000)/n
        for a,b in windows:
            avg={k:v[:,a:b].mean(1)*S for k,v in q.items()}
            for k in (7,8,9):
                fixed=str(k)+'_hstart';base=str(k)+'_native'
                refs=[base,str(k+1)+'_native']
                if k<9:refs.append(str(k+1)+'_temp')
                for other in refs:
                    diff=(avg[other]-avg[fixed])*D
                    lo,hi,_,_=intervals(diff,w)
                    idx=dict(split=phase,start=a,end=b,left=fixed,right=other,windows=n)
                    for j,key in enumerate(FIELDS):
                        idx[key+'_gain']=diff[:,j].mean();idx[key+'_lo']=lo[j];idx[key+'_hi']=hi[j]
                        idx[key+'_wins']=int((diff[:,j]>0).sum());idx[key+'_sign_p']=sign_p(diff[:,j])
                    rows.append(idx)
                    if a==4 and b==127 and other!=base:
                        print(phase,fixed,other,'NLL %.4f [%.4f, %.4f] KL %.4f [%.4f, %.4f] acc %.2f [%.2f, %.2f]'%
                              tuple(idx[key+'_'+p] for key in ('nll','kl','accuracy') for p in ('gain','lo','hi')))
    write(rows,OUT/'cross.csv')
    return rows

def chart(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    ink='#122e43';mute='#4b6373';hot='#bd4c33';teal='#087d74';paper='#f9fbfb'
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.labelcolor':ink,'ytick.color':ink,
                        'xtick.color':ink,'text.color':ink,'axes.titlecolor':ink})
    fig=plt.figure(figsize=(12.8,7.6),facecolor=paper)
    fig.text(.063,.935,'Одна позиция меняет прогнозы по всей строке',weight='bold',fontsize=22)
    fig.text(.063,.884,'LoopLM 2 × 10   •   48 непересекающихся участков каждого корпуса   •   123 прогноза на участок',color=mute,fontsize=12)
    l=0
    for phase,title in [('test_extra','WikiText-2'),('news_extra','AG News')]:
        x=data[phase]
        a=fig.add_axes([.075+l*.48,.504,.398,.288])
        a.set_facecolor(paper)
        a.set_title(title,fontsize=14,weight='bold',pad=10)
        values={key:(v[:,4:,3].mean(1)) for key,v in x.items()}
        for i,k in enumerate((7,8,9)):
            for offset,method,col in ((-.18,'native',hot),(.18,'hstart',teal)):
                v=values[str(k)+'_'+method]
                a.bar(i+offset,v.mean(),.325,color=col)
                a.text(i+offset,v.mean()+.07,f'{v.mean():.3f}'.replace('.',','),ha='center',color=col,weight='bold')
        a.set_xticks(np.arange(3),['7 циклов','8 циклов','9 циклов'])
        a.set_yticks([0.,.5,1.,1.5,2.]);a.set_ylim(0,2.62);a.set_xlim(-.52,2.52)
        a.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'.replace('.',',')))
        a.grid(axis='y',color='#d9e3e7');a.set_axisbelow(True)
        a.spines[:].set_visible(False);a.tick_params(length=0,pad=4)
        if l==0:a.set_ylabel('KL до полной модели, нат')
        b=fig.add_axes([.075+l*.48,.168,.398,.209])
        b.set_facecolor(paper)
        v=x['8_native'][:,4:,2].mean(1)-x['8_hstart'][:,4:,2].mean(1)
        z=np.sort(v)
        b.bar(np.arange(48),z,color=teal,width=.77)
        b.axhline(0,color=ink,lw=.7)
        b.set_yticks([0,.4,.8,1.2]);b.set_ylim(-.03,max(1.34,z.max()+.13));b.set_xlim(-1,48)
        b.set_xticks([]);b.spines[:].set_visible(False);b.tick_params(length=0,pad=4)
        b.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'.replace('.',',')))
        b.grid(axis='y',color='#d9e3e7');b.set_axisbelow(True)
        b.set_xlabel('48 участков по возрастанию выигрыша',labelpad=7)
        if l==0:b.set_ylabel('Снижение NLL, нат')
        b.text(.015,.875,f'8 циклов  •  {int((v>0).sum())} из 48 лучше',transform=b.transAxes,weight='bold',color=ink)
        l+=1
    fig.text(.075,.421,'■  Штатный ранний выход',color=hot,weight='bold',fontsize=11)
    fig.text(.414,.421,'■  Сдвиг первой позиции на недостающие циклы',color=teal,weight='bold',fontsize=11)
    fig.text(.066,.062,'Средние по позициям 4–126. Полная модель выполняет 10 циклов. При 8 циклах дополнительно обновляется только позиция 0.',color=mute,fontsize=10)
    fig.savefig(OUT/'hstart.png',dpi=180,facecolor=paper)
    fig.savefig(OUT/'hstart.pdf',facecolor=paper)
    fig.savefig(OUT/'preview.png',dpi=90,facecolor=paper)

if __name__=='__main__':
    meta,data=audit()
    compare(data)
    chart(data)
