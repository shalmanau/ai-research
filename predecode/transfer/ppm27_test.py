import os
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
from ppm27 import *
from string import ascii_lowercase
forms=['','a','two words','letter','small sentence with many words','a b','aabbaa',' car ']
for back,pad in [(False,False),(True,True)]:
 args=['cache/ppm27','--limit','2000000']+(['--reverse'] if back else [])+(['--pad'] if pad else [])+['--score-only','../cache/spell/train.bin','../cache/spell/news.bin']
 vs=scores(forms,train=('../cache/spell/train.bin','../cache/spell/news.bin'),reverse=back,pad=pad,limit=2000000,verify=True)
 alltext=[];pred=[];source=[]
 for s,(ins,rep,swap) in zip(forms,vs):
  assert np.all(ins[:,0]==0)
  pos=len(alltext);alltext.append(s)
  def record(u,delta):
   alltext.append(u);pred.append(delta);source.append((len(alltext)-1,pos))
  for j in range(len(s)+1):
   for k,c in enumerate(ascii_lowercase+' ',1):
    record(s[:j]+c+s[j:],ins[j,k])
    if j<len(s):record(s[:j]+c+s[j+1:],rep[j,k])
   if j<len(s):record(s[:j]+s[j+1:],rep[j,0])
   if j+1<len(s):record(s[:j]+s[j+1]+s[j]+s[j+2:],swap[j])
 full=np.array([float(v) for v in subprocess.check_output(args,input=''.join(u+'\n' for u in alltext).encode()).splitlines()])
 ref=np.array([full[j]-full[p] for j,p in source])
 err=np.max(abs(ref-np.array(pred)))
 print('back',back,'pad',pad,'edits',len(pred),'max_abs_error',err,flush=True)
 assert err<1e-5

# Independent conditional estimates by literal counting all substrings in a tiny corpus.
from collections import Counter
import tempfile,math
tiny='a small sentence with a small letter and letter a a b  aa aba aaaa small sentence xyz'
with tempfile.TemporaryDirectory(dir='cache') as root:
 path=Path(root)/'tiny.bin'
 path.write_bytes(bytes((ascii_lowercase+' ').index(c)+1 for c in tiny))
 for back in (False,True):
  tr=tiny[::-1] if back else tiny
  for order in (0,1,3,7):
   def direct_score(text):
    s=text[::-1] if back else text
    ans=0.
    for i,c in enumerate(s):
     p=(tr.count(c)+.1)/(len(tr)+2.7)
     for d in range(1,min(i,order)+1):
      context=s[i-d:i]
      cnt=Counter(tr[k] for k in range(d,len(tr)) if tr[k-d:k]==context)
      weight=len(cnt)+.5
      p=(cnt[c]+weight*p)/(sum(cnt.values())+weight)
     ans+=math.log(p)
    return ans
   ref=np.array([direct_score(s) for s in forms])
   args=['cache/ppm27','--order',str(order)]+(['--reverse'] if back else [])+['--score-only',str(path)]
   full=np.array([float(v) for v in subprocess.check_output(args,input=''.join(u+'\n' for u in forms).encode()).splitlines()])
   err=np.max(abs(ref-full))
   print('independent_counts',back,order,'max_abs_error',err,flush=True)
   assert err<1e-5
