"""One fitted process, exact local edit deltas, no external dependencies besides NumPy."""
import subprocess,os
from pathlib import Path
import numpy as np
def scores(texts,executable='cache/ppm27',train=('cache/spell/train.bin','cache/spell/news.bin'),order=6,reverse=False,pad=False,limit=0,verify=False):
 args=[str(executable),'--order',str(order)]
 if reverse:args.append('--reverse')
 if pad:args.append('--pad')
 if verify:args.append('--verify')
 if limit:args.extend(['--limit',str(limit)])
 args.extend(map(str,train))
 blob=subprocess.check_output(args,input=''.join(s+'\n' for s in texts).encode('ascii'))
 arr=np.frombuffer(blob,dtype='<f4')
 result=[];start=0
 for s in texts:
  n=len(s);a=start+(n+1)*28;b=a+n*28;c=b+max(0,n-1)
  result.append((arr[start:a].reshape(n+1,28),arr[a:b].reshape(n,28),arr[b:c]))
  start=c
 if start!=arr.size:raise ValueError((start,arr.size))
 return result
