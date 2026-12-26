"""Decode the raw benchmark while keeping all participant time series out of Git."""
from data import *
import subprocess,shutil,csv
def open_rows(subject,condition):
    return np.memmap(root/f'{subject}_{condition}.bin',mode='r',dtype='<f4').reshape(-1,56)
def extract(conditions=('ideal','self')):
    z=zipfile.ZipFile(source())
    sc=root/'parse'
    subprocess.run(['g++','-std=c++17','-O3','field/parse.cpp','-o',str(sc)],check=True)
    stats=[]
    t0=time.monotonic()
    for i in range(1,18):
        for sp in conditions:
            name=f'subject{i}_{sp}.log'
            if name not in z.namelist():continue
            f=root/f'{i}_{sp}.bin'
            if not f.exists():
                tmp=f.with_suffix('.part')
                with z.open(name) as original,tmp.open('wb') as out:
                    p=subprocess.Popen([str(sc)],stdin=subprocess.PIPE,stdout=out)
                    try:shutil.copyfileobj(original,p.stdin,4*1024*1024)
                    finally:p.stdin.close()
                    if p.wait()!=0:raise ValueError(name)
                tmp.replace(f)
            a=open_rows(i,sp)
            with z.open(name) as src:
                for j in range(20):
                    v=np.array([float(w) for w in src.readline().split()])
                    q=np.r_[v[0]+1e-6*v[1],v[2:-1].reshape(9,13)[:,:6].ravel(),v[-1]].astype('<f4')
                    assert np.array_equal(a[j],q,equal_nan=True)
            x=a[:,1:-1].reshape(len(a),9,6)
            y=a[:,-1]
            assert np.all(y==y.astype('int64'))
            stats.append(dict(subject=i,condition=sp,rows=len(x),invalid=np.count_nonzero(~np.isfinite(x)),
                     gaps=int(np.sum(abs(np.diff(a[:,0])-.02)>.005)),active=int(np.sum(y>0)),classes=len(np.unique(y[y>0])),
                     zero_devices=int((np.max(abs(x),axis=(0,2))==0).sum()),zero_rows=int(np.sum(np.max(abs(x),axis=(1,2))==0))))
            print(name,stats[-1],round(time.monotonic()-t0,1),flush=True)
            with open('results/realdisp_inventory.csv','w') as stream:
                w=csv.DictWriter(stream,fieldnames=stats[0]);w.writeheader();w.writerows(stats)
if __name__=='__main__':extract(tuple(sys.argv[1:]) or ('ideal','self'))
