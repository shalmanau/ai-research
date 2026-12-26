"""Cluster-paired descriptive intervals and a plot of raw overlap conditions."""
from publication import *
from xml.sax.saxutils import escape
COND=(0,102,256,410,512,-1)
def analyze():
 records=[];history={};stats=[]
 use_roles=len(list((ROOT/'role').glob('*.npz')))==90
 for info in (ROOT/'dose_rows.csv',ROOT/'role_details.csv'):
  if info.exists() and (info.name=='dose_rows.csv' or use_roles):
   with info.open() as f:
    for row in csv.DictReader(f):
     history[row['language'],int(row['cohort']),row['condition'],row['task'],row['method']]=float(row['score'])
 data={};testids=None
 for l in NATIVE:
  for i in range(3):
   for k in COND:
    key=l+'_'+str(i)+'_'+str(k)+'.npz'
    with np.load(ROOT/'dose'/key) as f:d=dict(f)
    if use_roles and k in (0,-1,512):
     with np.load(ROOT/'role'/key) as f:
      for field in ('training','english','test'):assert np.array_equal(f[field],d[field])
      d.update(dict(f))
    if testids is None:testids=d['test']
    assert np.array_equal(testids,d['test']) and len(set(d['training'])&set(d['english']))==max(k,0)
    for task in TASKS:
     keys=[m[len(task)+1:] for m in d if m.startswith(task+'_') and not m.endswith(('_truth','_training'))]
     for m in keys:
      obs=d[task+'_'+m];truth=d[task+'_truth'];ok=(np.atleast_2d(obs)==truth).mean(0)
      ref=history[l,i,'strict' if k<0 else str(k),task,m]
      assert abs(ok.mean()-ref)<1e-10
      data[l,i,k,task,m]=ok.astype('float32')
 W=draws(len(testids))
 for task in TASKS:
  for k in COND:
   names=sorted({m for l,i,j,t,m in data if t==task and j==k})
   mats={m:np.stack([[data[l,i,k,task,m] for l in NATIVE] for i in range(3)]) for m in names}
   for m,x in mats.items():
    means=x.mean((1,2),dtype='float64')
    stats.append(dict(task=task,condition='strict' if k<0 else str(k),method=m,cohort0=means[0],cohort1=means[1],cohort2=means[2],min_cohort=means.min(),max_cohort=means.max(),score=means.mean()))
   for name in ('graphonly','propagate','consensus'):
    targets=[m for m in names if m!=name]
    differences=np.stack([mats[name]-mats[m] for m in targets])
    estimates=W@differences.mean((1,2)).T
    for j,m in enumerate(targets):
     d=differences[j];lo,hi=np.quantile(estimates[:,j],[.025,.975])
     records.append(dict(task=task,condition='strict' if k<0 else str(k),method=name,control=m,n_test_ids=len(testids),n_lang=len(NATIVE),n_cohorts=len(d),lang_wins=int((d.mean((0,2))>0).sum()),cohort_wins=int((d.mean((1,2))>0).sum()),delta=float(d.mean(dtype='float64')),low=float(lo),high=float(hi)))
 dump('dose_cohorts',stats);dump('dose_ci',records)
def plot():
 rows=list(csv.DictReader((ROOT/'dose_summary.csv').open()))
 vals={(r['task'],int(r['condition']),r['method']):float(r['score'])*100 for r in rows if r['group']=='all' and r['condition']!='strict'}
 assert len(vals)==80
 styles={'consensus':('#006451','Восемь языков'),'propagate':('#3162a9','Два языка'),'oracle':('#8b4e17','Верные местные метки'),'majority':('#6d7575','Частый класс')}
 svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="580" viewBox="0 0 1180 580" role="img" aria-labelledby="title description">','<title id="title">Роль общих команд при переносе разметки</title>','<desc id="description">Средняя точность по 10 языкам и трём выборкам. Две линии переноса растут с увеличением пересечения обучающих списков.</desc>','<rect width="1180" height="580" fill="#fafbf6"/>','<g font-family="DejaVu Sans, Arial, sans-serif">']
 def label(x,y,s,size=14,w=400,anchor='start',color='#173a32'):
  svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{w}" fill="{color}">{escape(str(s))}</text>')
 def line(x,y,a,b,color,width=1,dash=''):
  svg.append(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash or "none"}" stroke-linecap="round"/>')
 label(46,45,'Как число общих команд влияет на перенос',30,700)
 label(47,76,'MASSIVE  ·  10 языков  ·  3 выборки по 512 команд  ·  2 974 новых запроса на каждом языке',17,400,color='#4c605b')
 for x,m in zip([50,295,515,850],styles):
  c,desc=styles[m];line(x,111,x+27,111,c,3,'6 4' if m in ('majority','oracle') else '')
  label(x+40,117,desc,16,600)
 for view,(task,title) in enumerate([('massive','18 тем'),('intents','60 намерений')]):
  base=89+572*view
  label(base,165,title,22,650)
  xx=lambda k:base+430*k/512
  yy=lambda v:463-3.42*v
  for tick in range(0,81,20):
   y=yy(tick);line(base,y,base+430,y,'#ced8d2')
   label(base-11,y+5,str(tick)+'%',14,400,'end','#50675e')
  for k in COND[:-1]:
   label(xx(k),489,str(round(k*100/512))+'%',14,400,'middle','#50675e')
  for m in ('majority','oracle','propagate','consensus'):
   c=styles[m][0];q=[(xx(k),yy(vals[task,k,m])) for k in COND[:-1]]
   for a,b in zip(q,q[1:]):line(*a,*b,c,3,'6 4' if m in ('majority','oracle') else '')
   if m in ('propagate','consensus'):
    for x,y in q:svg.append(f'<circle cx="{x}" cy="{y}" r="4.3" fill="{c}" stroke="white" stroke-width="1"/>')
   if m=='consensus':
    for k,(x,y) in zip(COND[:-1],q):label(x,y-12,('%.1f'%vals[task,k,m]).replace('.',','),14,700,'middle',c)
   if m in ('majority','oracle'):
    label(base+440,q[-1][1]+5,('%.1f'%vals[task,512,m]).replace('.',','),13,500,color=c)
 label(590,529,'Доля общих записей в английском и целевом списках',17,600,'middle')
 label(590,558,'По вертикали показана точность на официальном тесте. Восемь языков включают шесть вспомогательных списков.',14,400,'middle','#50675e')
 svg.extend(['</g>','</svg>'])
 (ROOT/'dose.svg').write_text('\n'.join(svg))
if __name__=='__main__':analyze();plot()
