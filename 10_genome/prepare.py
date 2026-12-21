"""Rebuild the provided array archive from verified upstream IDX files."""
import gzip
import hashlib
from pathlib import Path
import urllib.request
import numpy as np

FILES=['train-images-idx3-ubyte.gz','train-labels-idx1-ubyte.gz',
       't10k-images-idx3-ubyte.gz','t10k-labels-idx1-ubyte.gz']
URL={'mnist':'https://storage.googleapis.com/cvdf-datasets/mnist/',
     'fashion':'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'}
SHA={'mnist':['440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
              '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
              '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
              'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6'],
     'fashion':['3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84',
                'a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845',
                '346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073',
                '67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5']}

def make(cache=None):
    arrays={}
    for name in URL:
        for i,(tag,f) in enumerate(zip(['train_x','train_y','test_x','test_y'],FILES)):
            if cache is None:
                with urllib.request.urlopen(URL[name]+f,timeout=120) as fd:
                    data=fd.read()
            else:
                data=(cache/(('fash-' if name=='fashion' else '')+f)).read_bytes()
            assert hashlib.sha256(data).hexdigest()==SHA[name][i]
            a=np.frombuffer(gzip.decompress(data),dtype=np.uint8,offset=16 if i%2==0 else 8)
            if i%2==0:
                a=a.reshape(-1,28,28)
            if i<2:
                a=a[:6000]
            if i==0:
                # Store the exact integer sum in each 4x4 block, not the original training photos
                a=np.pad(a,((0,0),(2,2),(2,2))).reshape(-1,8,4,8,4).sum((2,4),dtype=np.uint16)
            arrays[name+'_'+tag]=a
    np.savez_compressed('images.npz',**arrays)

if __name__=='__main__':
    make()
