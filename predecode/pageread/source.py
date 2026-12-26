"""Public SROIE word boxes. We never export images or strings."""
from pathlib import Path
import numpy as np,sys,os
from collections import Counter
import re,hashlib
from visiongrid import visiongrid as V
V.CACHE=Path(os.environ.get('PAGE_DIR','/dev/shm/page'))
V.CACHE.mkdir(parents=True,exist_ok=True)
def get(split):
    f=V.fetch(V.SROIE+'data/'+split+'-00000-of-00001.parquet',split+'.parquet',*V.PARQUET[split])
    return V.pq.ParquetFile(f)
def meta(p):
    rows=p.read(columns=['key','entities','words','bboxes','image_size'],use_threads=False).to_pylist()
    return rows
def stats():
    data=meta(get('train'));print(len(data))
    for mode in ('money','digits','box'):
        sizes=[];boxes=[];digs=[]
        for r in data:
            w,h=r['image_size']['width'],r['image_size']['height']
            cnt=0
            for z,b in zip(r['words'],r['bboxes']):
                q=z.strip()
                if mode=='money' and not V.amount(q):continue
                if mode=='digits' and not (re.fullmatch(r'[0-9 ,./-]{2,18}',q) and len(V.digits(q))>=2):continue
                x,y,X,Y=b
                if not 0<=x<X<=w or not 0<=y<Y<=h:continue
                boxes.append((Y-y)*192/w);cnt+=1;digs.append(len(V.digits(q)))
            sizes.append(cnt)
        print(mode,len(boxes),sum(v if v>=4 else 0 for v in sizes),np.quantile(sizes,[0,.25,.5,.75,.9,.95,1]),np.quantile(boxes,[.1,.25,.5,.75,.9]),np.median(digs),flush=True)
if __name__=='__main__':stats()
