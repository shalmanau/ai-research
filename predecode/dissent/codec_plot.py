"""Generate a standalone Russian figure summarizing the transport ablations."""
from pathlib import Path
from html import escape
import csv
root=Path(__file__).resolve().parent/'results'
def total(name):
 with (root/f'channel_codec_{name}.csv').open() as f:return {r['method']:r for r in csv.DictReader(f) if r['group']=='all20'}
s=total('summary');v=total('mean')
blue='#194998';mint='#047b6d';charcoal='#17273e';gray='#45596e';red='#b14236';line='#d6e0e9'
def fmt(x,digits=2):return f'{float(x):.{digits}f}'.replace('.',',')
def count(x):return f'{int(x):,}'.replace(',',' ')
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1470" height="1000" viewBox="0 0 1470 1000">','<title>Точность передачи корреляций E5</title>','<rect width="100%" height="100%" fill="white"/>']
def label(x,y,t,z=17,c=charcoal,w=400,a='start'):
 svg.append(f'<text x="{x}" y="{y}" text-anchor="{a}" font-family="DejaVu Sans, sans-serif" font-size="{z}" fill="{c}" font-weight="{w}">{escape(str(t))}</text>')
def block(x,y,w,h,c,r=0):
 svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
def rule(y):block(40,y,1390,1,line)
label(40,56,'Как сохранить слабые направления E5 при передаче матрицы',34,charcoal,700)
label(40,95,'20 карт по 384 канала. На одной стороне 1 536 английских команд, на другой 512 предложений Tatoeba.',20,gray)
label(40,125,'В обоих направлениях передаётся по одной матрице в одинаковом формате. Метод восстановления везде один и тот же.',18,gray)
block(40,147,1390,62,'#eef4fc',6)
label(55,185,'Способ записи',18,charcoal,700)
def head(x,t,b):
 label(x,172,t,16,charcoal,700,'end');label(x,193,b,16,gray,400,'end')
head(499,'Байт','за матрицу');head(665,'Ошибка','матрицы, %');head(799,'Сходство','для q₂');head(913,'Сходство','для q₃');head(1204,'Позиции','из 7 680');head(1303,'Точно','из 20');head(1413,'Принято','ошибок')
choices=[
 ('f32','Прямая запись F32'),('f16','Прямая запись F16'),('f16_psd','F16 с проекцией на PSD'),
 ('chol16','Холецкий F16'),('root16','Симметричный корень F16'),
 ('raw8','Прямая запись 8 бит'),('mu8','Прямая запись μ8'),
 ('chol8','Холецкий 8 бит'),('chol_mu8','Холецкий μ8'),
 ('root8','Симметричный корень 8 бит'),('root_mu8','Симметричный корень μ8'),
 ('eig2_i8','μ8 и два направления int8'),('eig3_i8','μ8 и три направления int8'),('eig3_f16','μ8 и три направления F16')]
for i,(k,name) in enumerate(choices):
 m=s[k];g=v[k];y=237+41*i
 if k in ['f32','chol_mu8','root_mu8','eig3_i8']:block(40,y-24,1390,35,'#f1f8f6',4)
 r=float(m['rate']);ink=red if r<.5 else mint if r>.95 else blue
 if k in ('raw8','chol8','eig2_i8'):rule(y-28)
 label(55,y,name,17,charcoal,400)
 label(499,y,count(m['bytes_per_matrix']),17,gray,400,'end')
 label(665,y,fmt(float(g['target_relative'])*100,3),17,gray,400,'end')
 label(799,y,fmt(g['target_cos2'],4),17,charcoal,400,'end')
 label(913,y,fmt(g['target_cos3'],4),17,charcoal,400,'end')
 block(945,y-13,176,12,'#e1e9ed',5)
 block(945,y-13,max(1.5,176*r),12,ink,5)
 label(1204,y,count(m['hits']),17,ink,700,'end')
 label(1303,y,m['exact'],17,charcoal,700,'end')
 label(1413,y,m['accepted_wrong'],17,gray,400,'end')
rule(797)
label(40,833,'Почему важны именно эти направления',22,blue,700)
vals=[count(s[k]['hits']) for k in ('swap_numerators','swap_both','joint_shuffle','independent_shuffle')]
label(40,866,f'Обмен q₂ и q₃ с одной стороны оставляет {vals[0]} верных позиций. При обмене с обеих сторон остаётся {vals[1]}.',18)
label(40,896,f'При перемешивании компонент q₂ и q₃ вместе верных позиций {vals[2]}, при независимом перемешивании {vals[3]}.',18)
label(40,937,'μ8 означает логарифмическое преобразование с μ = 31 перед округлением. У факторов диагональ записана в F16.',16,gray)
label(40,963,'Ошибка и сходство усреднены по целевым матрицам. Показаны относительная норма Фробениуса и модули косинусов.',16,gray)
label(40,989,'В последнем столбце указано число ошибочных карт, прошедших повторное назначение строк при λ = 2.',16,gray)
svg.append('</svg>')
(root/'channel_codec.svg').write_text('\n'.join(svg)+'\n')
