"""Offline demo of recalibrating the spatial axes of a split image classifier."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import argparse,hashlib,io
from pathlib import Path
import numpy as np
import torch as t
from torch import nn
from axis_adapter import calibrate,adaptive_calibrate

t.set_num_threads(1)
BASE=Path(__file__).resolve().parent
SEEDS=(173,821)


def network(weights):
    """The trained CNN takes 2x2 patches with subpixel RGB values as channels."""
    layers=[];c=12
    for width in (24,48,80,96):
        layers.extend([nn.Conv2d(c,width,3,padding=1,bias=False),nn.BatchNorm2d(width),
                       nn.ReLU(),nn.MaxPool2d(2)])
        c=width
    m=nn.Module()
    m.layers=nn.Sequential(*layers)
    m.head=nn.Sequential(nn.Flatten(),nn.Dropout(.2),nn.Linear(96,10))
    m.load_state_dict({key:t.from_numpy(weights[key]) for key in m.state_dict()})
    return m.eval()


def patches(a):
    x=t.from_numpy(a.reshape(-1,16,2,16,2,3).transpose(0,1,3,2,4,5).reshape(-1,16,16,12))
    x=x.float()/127.5-1. if x.dtype==t.uint8 else x
    return x.permute(0,3,1,2)


def generated(n):
    """Fresh Gaussian fields. This option tests the code without any image corpus."""
    rng=np.random.default_rng(945231)
    f=np.fft.fftfreq(32)
    rad=np.sqrt(f[:,None]**2+f[None,:]**2);rad[0,0]=1
    amp=rad**(-1.2);amp[0,0]=0
    amp=amp/np.sqrt((amp**2).mean())
    z=rng.standard_normal((n,32,32,4),dtype='float32')
    y=np.fft.ifft2(np.fft.fft2(z,axes=(1,2))*amp[None,:,:,None],axes=(1,2)).real
    x=.40*(.72**.5*y[:,:,:,:1]+.28**.5*y[:,:,:,1:])
    return x.clip(-1,1).astype('float32')


def test_data(path):
    from PIL import Image
    import pyarrow.parquet as pq
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    if h.hexdigest()!='98776c529bb146a9c791229df74a5cf076be9b43d82dbbd334b6a7788d73dc68':
        raise ValueError('Different source file. See README for the exact revision.')
    rows=[]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512,columns=['img'],use_threads=False):
        for rec in batch[0].to_pylist():
            rows.append(np.array(Image.open(io.BytesIO(rec['bytes']))))
    if len(rows)!=10000:raise ValueError('Wrong number of examples')
    return np.stack(rows)


def incoming(perm,sign):
    """A different simulated tensor convention for each group."""
    address=np.arange(64);source=np.zeros_like(address)
    for j,k in enumerate(perm):source|=(((address>>j)&1)^sign[k])<<k
    return source


def classify(m,x):
    z=t.from_numpy(np.ascontiguousarray(x)).permute(0,3,1,2)
    return t.cat([m.head(m.layers[4:](a)) for a in z.split(64)]).argmax(1).numpy()


@t.inference_mode()
def measure(images,seed,k,adaptive,assets):
    with np.load(assets/f'cnn-{seed}.npz',allow_pickle=False) as pack:
        m=network(pack)
        priors={name:pack[name] for name in ('white','pink')}
    n=len(images)//17
    rng=np.random.default_rng(912873)
    rows=rng.permutation(len(images))[:17*n].reshape(-1,17)
    draw=np.random.default_rng(193032)
    pi=np.stack([draw.permutation(6) for _ in range(n)])
    sign=draw.integers(2,size=(n,6))
    observed=np.stack([incoming(a,b) for a,b in zip(pi,sign)])
    methods=['unadjusted','white','pink']
    if adaptive:methods+=['adaptive']
    full=[]
    for rr in np.array_split(rows,max(1,(n+31)//32)):
        cal=images[rr[:,:16 if adaptive else k]]
        a=m.layers[:4](patches(cal)).permute(0,2,3,1).contiguous().numpy()
        a=a.reshape(len(rr),-1,64,24)
        shifted=np.take_along_axis(a,observed[len(full):len(full)+len(rr),None,:,None],axis=2)
        for group in shifted:
            x=group.reshape(-1,8,8,24)
            routes={name:(calibrate(prior,x[:k]).spatial_index,k) for name,prior in priors.items()}
            routes['unadjusted']=(np.arange(64),0)
            if adaptive:
                best,count=adaptive_calibrate(priors['pink'],iter(x),scaled_gap=5.750049529628087)
                routes['adaptive']=(best.spatial_index,count)
            full.append(routes)
    # No held-out query enters calibration. All methods receive the same test examples.
    clean=m.layers[:4](patches(images[rows[:,16]])).permute(0,2,3,1).contiguous().numpy()
    actual=classify(m,clean)
    fresh=np.take_along_axis(clean.reshape(n,64,24),observed[:,:,None],axis=1)
    results={}
    for key in methods:
        index=np.stack([entry[key][0] for entry in full])
        aligned=np.take_along_axis(fresh,index[:,:,None],axis=1).reshape(n,8,8,24)
        exact=(np.take_along_axis(observed,index,axis=1)==np.arange(64)).all(1)
        agreement=classify(m,aligned)==actual
        if not agreement[exact].all():raise ArithmeticError('Different prediction after a correct layout')
        results[key]=np.column_stack([exact,agreement,[entry[key][1] for entry in full]])
    return results


def main():
    parser=argparse.ArgumentParser(description='Offline recalibration of a frozen CNN on CPU')
    parser.add_argument('--parquet',help='Path to the pinned CIFAR-100 test parquet file')
    parser.add_argument('--examples',choices=(1,4,16),type=int,default=4)
    parser.add_argument('--adaptive',action='store_true',help='Also evaluate adaptive stopping at 1,4,16')
    parser.add_argument('--assets',type=Path,default=BASE)
    args=parser.parse_args()
    if args.parquet:
        inputs=test_data(args.parquet)
        print('CIFAR-100 test images, no class labels. Measuring CIFAR-10 prediction agreement.')
    else:
        inputs=generated(64*17)
        print('Synthetic self-test. Use --parquet for the CIFAR-100 experiment.')
    scores=[measure(inputs,s,args.examples,args.adaptive,args.assets) for s in SEEDS]
    print(f'{len(inputs)//17} disjoint groups per model, two frozen CIFAR-10 CNNs')
    print('method           exact layout   same prediction   mean maps')
    for key in scores[0]:
        exact,agree,used=np.stack([s[key] for s in scores]).mean((0,1))
        print(f'{key:<14} {100*exact:10.2f}% {100*agree:15.2f}% {used:10.2f}')

if __name__=='__main__':main()
