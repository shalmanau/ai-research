from train import *
import subprocess,hashlib
def run(seed,split):
 store=Path('cache/ring/count');store.mkdir(exist_ok=True,parents=True)
 res=Path('results/ring');res.mkdir(exist_ok=True,parents=True)
 tr,_=data(64,'train');test,docs=data(64,split)
 gen=t.Generator().manual_seed(seed+137)
 ix=t.cat([t.randint(len(tr),(12,),generator=gen) for _ in range(1000)])
 x=tr[ix].numpy()
 prefix=store/f'count{seed}_{split}'
 x.tofile(store/'train.bin');test.numpy().tofile(store/'eval.bin')
 print('split',split,seed,'training_sha256',hashlib.sha256(x.tobytes()).hexdigest(),flush=True)
 with open(res/(prefix.name+'.csv'),'w') as log:
  subprocess.run([str(store/'ngram'),str(store/'train.bin'),str(store/'eval.bin'),str(prefix)],check=True,stdout=log)
 print((res/(prefix.name+'.csv')).read_text(),flush=True)
 results={}
 for f in store.glob(prefix.name+'-*.bin'):
  metrics=np.fromfile(f,dtype='float32').reshape(len(docs),64,2)
  results[f.stem.split('-')[-1]]=metrics
 np.savez_compressed(res/(prefix.name+'.npz'),docs=docs,**results)
if __name__=='__main__':
 store=Path('cache/ring/count');store.mkdir(exist_ok=True,parents=True)
 subprocess.run(['g++','-std=c++17','-O3','ring/ngram.cpp','-o',str(store/'ngram')],check=True)
 for seed in sys.argv[2:]:run(int(seed),sys.argv[1])
