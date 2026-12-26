"""Generate a small standalone LayerNorm rewrite exercise, with no text corpus."""
from pathlib import Path
import base64,hashlib,json,gzip,sys
D=Path('data/affine_demo.json')
HERE=Path('Jdemo')
OUT=Path('examples/affine')
def prepare():
 import numpy as np
 from affine_rotation import representations,get
 import torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 info=get(Path('results/affine/e5m.npz'))
 raw,x,pre,strip,donor=representations('e5m',info)
 errors=get(Path('results/affine_adjust/e5m.npz'))
 assert len(x)==1536
 ids=np.r_[info['bank'],info['queries'][:8]]
 text={int(z['id']):z['label'] for z in map(json.loads,gzip.open('data/massive-en-train.json.gz','rt'))}
 names=dict(zip('alarm audio calendar cooking datetime email general iot lists music news play qa recommendation social takeaway transport weather'.split(),
                'Будильник|Громкость|Календарь|Кулинария|Дата и время|Почта|Разговор|Умный дом|Списки|Музыка|Новости|Воспроизведение|Вопрос|Рекомендации|Сообщения|Доставка|Транспорт|Погода'.split('|')))
 pack=lambda a:base64.b64encode(np.asarray(a,dtype='<f4').tobytes()).decode()
 data=dict(ids=ids.tolist(),themes=[names[text[i]] for i in ids],old=pack(x[256:264]),r=info['radius'][256:264].tolist(),
           strip=pack(strip[:264]),donor=pack(donor[:264]))
 for k in ('gain','bias','donor_gain','donor_bias'):data[k]=pack(info[k])
 compact=dict(ids=ids[256:],radius=info['radius'][256:264],y=x[256:264].astype('f'),donor=donor[256:264].astype('f'),strip=strip[256:264].astype('f'))
 for k in ('gain','bias','donor_gain','donor_bias'):compact[k]=info[k].astype('f')
 OUT.mkdir(exist_ok=True,parents=True)
 np.savez_compressed(OUT/'examples.npz',**compact)
 res={}
 for fmt in ('fp16','int8'):
  for case in ('nearest','measured_pair','actual_pair'):
   key=fmt+'_'+case+'_'
   res[fmt+'_'+case]={k:errors[key+k][:8].tolist() for k in ('h','changed','dist','strip_neighbor','donor_neighbor','strip_error','donor_error')}
 res['direct']={k:info[k+'_reference'][:8].tolist() for k in ('strip','donor')}
 D.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')))
 (HERE/'affine_expected.json').write_text(json.dumps(res,indent=2)+'\n')
def masks():
 import numpy as np
 from affine_adjust import brackets,encode
 out=HERE/'affine_expected.json'
 expected=json.loads(out.read_text())
 with np.load(OUT/'examples.npz') as res:q=dict(res)
 y=q['y'].astype('d');g=q['gain'].astype('d');b=q['bias'].astype('d')
 for fmt in ('fp16','int8'):
  lo,hi,near,scale=brackets(y,fmt)
  for method in ('nearest','measured_pair','actual_pair'):
   key=fmt+'_'+method
   x=near
   if method!='nearest':
    code=encode(y,g,b,fmt,None if method=='measured_pair' else q['radius'])
    x=code.astype('d') if fmt=='fp16' else code[0].astype('d')*code[1].astype('d')[:,None]
   assert np.all((x==lo)|(x==hi))
   assert np.array_equal((x!=near).sum(1),expected[key]['changed'])
   assert np.allclose(np.linalg.norm(x-y,axis=1),expected[key]['dist'],atol=1.e-12,rtol=1.e-12)
   expected[key]['flip']=[base64.b64encode(row.tobytes()).decode() for row in np.packbits(x!=near,axis=1,bitorder='little')]
 out.write_text(json.dumps(expected,indent=2)+'\n')
 print('Checked 48 coordinate masks from the full study.')
def render():
 target=HERE/'affine.html'
 shell=(HERE/'affine_shell.html').read_text()
 for key,v in [('DATA',D.read_text()),('OPS',(HERE/'affine_ops.js').read_text()),('VIEW',(HERE/'affine_view.js').read_text())]:
  assert shell.count('%%'+key+'%%')==1
  shell=shell.replace('%%'+key+'%%',v)
 target.write_text(shell)
 assert target.stat().st_size<1300000
 print(target,target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest())
if __name__=='__main__':
 assert set(sys.argv[1:])<={'prepare','render','masks'}
 if 'prepare' in sys.argv:prepare()
 if 'masks' in sys.argv or 'prepare' in sys.argv:masks()
 if 'render' in sys.argv or len(sys.argv)==1:render()
