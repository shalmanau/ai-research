"""Compare the standalone numerical encoder to cached FP32 Transformers output."""
from kaggle_e5 import *
t.set_num_threads(1);t.set_num_interop_threads(1)
model=E5(Path('../cache/multilingual-e5-small'))
for l,sp in [('en','train'),('de','test')]:
 key,ids,text,sha=next(examples(l,sp,Path('data')))
 truth=np.load(Path('data/e5')/(key+'.npz'))
 assert np.array_equal(ids,truth['ids'])
 ix=np.random.default_rng(982).permutation(len(ids))[:19]
 pred,tokens=model.encode([text[i] for i in ix])
 z=truth['vec'][ix]
 err=float(np.max(abs(pred-z)))
 print(key,'max component error',err,'min cosine',float((pred*z).sum(1).min()),flush=True)
 assert err<1e-5
