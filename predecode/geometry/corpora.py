"""Public datasets. Preserve official test partitions, fit choices only on training partitions."""
import sys,io,hashlib,time,requests,os,zipfile,bz2,json
from pathlib import Path
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
DATA=Path('cache/geometry')
MODELS={
'mnist':('ylecun/mnist','77f3279092a1c1579b2250db8eafed0ad422088c','mnist'),
'fashion':('zalando-datasets/fashion_mnist','531be5e2ccc9dba0c201ad3ae567a4f3d16ecdd2','fashion_mnist'),
'cifar':('uoft-cs/cifar10','0b2714987fa478483af9968de7c934580d0bb9a2','plain_text'),
'svhn':('ufldl-stanford/svhn','f9e1717d73324ebbc1ece84267ccd80d0aca0690','cropped_digits')}
URL={
'har.zip':'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip',
'usps.bz2':'https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.bz2',
'usps.t.bz2':'https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2',
'speech.zip':'https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip'}
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(name,url=None):
    if name=='speech.zip' and Path('../frontier/cache/speech.zip').exists():
        p=Path('../frontier/cache/speech.zip')
        assert sha(p)=='49650f2341b26d886b46b3f4fb8fed59e30300b17550f1ee4a768b3106cf93a0'
        return p
    DATA.mkdir(parents=True,exist_ok=True)
    p=DATA/name
    if not p.exists():
        for i in range(4):
            try:
                tmp=DATA/(name+'.'+str(os.getpid())+'.tmp')
                with requests.get(url or URL[name],timeout=150,stream=True) as resp:
                    resp.raise_for_status()
                    with tmp.open('wb') as f:
                        for c in resp.iter_content(2**20):f.write(c)
                tmp.replace(p);break
            except Exception:
                if i==3:raise
                time.sleep(2**i)
    print(name,p.stat().st_size,sha(p),flush=True)
    return p
def readhar(sp):
    p=get('har.zip');z=zipfile.ZipFile(p)
    joints=[a for a in z.namelist() if a.endswith('HAR Dataset.zip')]
    if joints:z=zipfile.ZipFile(io.BytesIO(z.read(joints[0])))
    def get1(f):
        suffix='/'+sp+'/'+f+'_'+sp+'.txt'
        file=next(a for a in z.namelist() if a.endswith(suffix) and '__MACOSX' not in a)
        return np.loadtxt(io.BytesIO(z.read(file)),dtype='f')
    return get1('X'),get1('y').astype('int64')-1,get1('subject').astype('int64')
def images(name,sp):
    if name=='usps':
        from sklearn.datasets import load_svmlight_file
        fn='usps'+('.t' if sp=='test' else '')+'.bz2'
        x,y=load_svmlight_file(str(get(fn)),n_features=256,zero_based=False)
        return np.uint8(np.round((x.toarray()+1)*127.5)).reshape(-1,16,16),y.astype('int64')-1
    ds,rev,folder=MODELS[name]
    url='https://huggingface.co/datasets/'+ds+'/resolve/'+rev+'/'+folder+'/'+sp+'-00000-of-00001.parquet'
    f=pq.ParquetFile(get(name+'-'+sp+'.parquet',url))
    ims=[];ys=[]
    for batch in f.iter_batches(batch_size=2048):
        d=batch.to_pydict()
        which='img' if 'img' in d else 'image'
        z=[np.asarray(Image.open(io.BytesIO(x['bytes']))) for x in d[which]]
        ims.append(np.stack(z))
        ys.append(d['label'])
    return np.concatenate(ims),np.concatenate(ys)
def array(name,sp):
    path=DATA/(name+'-'+sp+'.npz')
    if not path.exists():
        v=readhar(sp) if name=='har' else images(name,sp)
        np.savez(path,**dict(zip(('x','y','subject'),v)))
    with np.load(path) as a:return tuple(a[z] for z in a.files)
def main():
    for name in sys.argv[1:]:
        try:
            if name in URL:get(name);continue
            for sp in ('train','test'):
                a,b,*c=array(name,sp)
                print(name,sp,a.shape,b.shape,b.min(),b.max(),round(float(a.mean()),2),np.bincount(b),flush=True)
        except Exception as e:print('ERROR',name,str(e)[:250],flush=True)
if __name__=='__main__':main()
