"""Public data, checksums and pixel averaging. Only stdlib and numpy."""
from pathlib import Path
import gzip
import hashlib
import urllib.request
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCES = {'fashion':'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/',
           'mnist':'https://ossci-datasets.s3.amazonaws.com/mnist/'}
NAMES = {'fashion': ['футболка', 'брюки', 'пуловер', 'платье', 'пальто', 'сандалия', 'рубашка', 'кроссовка', 'сумка', 'ботинок'],
         'mnist':list('0123456789')}
SHA256 = {('fashion', 't10k-images-idx3-ubyte.gz'): '346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073',
 ('fashion', 't10k-labels-idx1-ubyte.gz'): '67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5',
 ('fashion', 'train-images-idx3-ubyte.gz'): '3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84',
 ('fashion', 'train-labels-idx1-ubyte.gz'): 'a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845',
 ('mnist', 't10k-images-idx3-ubyte.gz'): '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
 ('mnist', 't10k-labels-idx1-ubyte.gz'): 'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6',
 ('mnist', 'train-images-idx3-ubyte.gz'): '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
 ('mnist', 'train-labels-idx1-ubyte.gz'): '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c'}

def raw(dataset, name):
    file = ROOT/'cache'/dataset/name
    if not file.exists():
        file.parent.mkdir(parents=True,exist_ok=True)
        with urllib.request.urlopen(SOURCES[dataset]+name, timeout=120) as r:
            binary=r.read()
        if hashlib.sha256(binary).hexdigest()!=SHA256[dataset,name]:
            raise ValueError(f'Bad download: {name}')
        file.write_bytes(binary)
    blob=file.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=SHA256[dataset,name]:
        raise ValueError(f'Checksum failed: {file}')
    return gzip.decompress(blob)

def original(dataset):
    parts=[]
    for split in ['train','t10k']:
        y=np.frombuffer(raw(dataset,split+'-labels-idx1-ubyte.gz'),np.uint8,offset=8).astype(int)
        x=np.frombuffer(raw(dataset,split+'-images-idx3-ubyte.gz'),np.uint8,offset=16)
        x=x.reshape(len(y),14,2,14,2).mean((2,4),dtype=np.float32).reshape(len(y),-1)/255.
        parts.append((x,y))
    return parts

def load(dataset):
    file=ROOT/(dataset+'_14.npz')
    if not file.exists():
        return original(dataset)
    with np.load(file) as z:
        return [(z[s+'_sum'].astype('float32')/1020.,z[s+'_label'].astype(int))
                for s in ['train','test']]

def rebuild():
    for dataset in SOURCES:
        arrays={}
        src=original(dataset)
        for tag,(x,y) in zip(['train','test'],src):
            arrays[tag+'_sum']=np.rint(x*1020.).astype('uint16')
            arrays[tag+'_label']=y.astype('uint8')
        np.savez_compressed(ROOT/(dataset+'_14.npz'),**arrays)
        for (x,y),(xx,yy) in zip(src,load(dataset)):
            assert np.array_equal(x,xx) and np.array_equal(y,yy)

if __name__=='__main__':
    rebuild()
