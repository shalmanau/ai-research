"""Re-fit from target-language strings and *inferred English labels only*. Compare the saved labels before export."""
from official import *
import base64,collections
from sklearn.feature_extraction.text import TfidfVectorizer
ROOT=Path('demo')
DEMO=['ru','de','nl','ar']
def encode(x):
 return base64.b64encode(np.ascontiguousarray(x).tobytes()).decode('ascii')
def pack(l):
 path=Path('results/official')/(l+'_1.0')
 z=np.load(path.with_suffix('.0.npz'));metrics=json.loads(path.with_suffix('.0.json').read_text())
 X,uid,Y=prep_text(l);u=z['training']
 assert np.array_equal(uid,z['test'])
 tf=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),sublinear_tf=True,dtype=np.float32)
 C=tf.fit_transform([X[int(i)] for i in u])
 K=(C@C.T).toarray()
 # No native labels, oracle labels, or graph correspondences enter the readout.
 tx=C.tocsc();tx.sort_indices()
 pack=dict(words=tf.get_feature_names_out().tolist(),idf=encode(tf.idf_.astype('<f4')),ptr=encode(tx.indptr.astype('<u4')),idx=encode(tx.indices.astype('<u2')),values=encode(tx.data.astype('<f4')),n=C.shape[0])
 predictions=[];chk={};labels=[];b=[];stats={}
 meth=['propagate']+(['consensus'] if 'consensus_ids' in z else [])
 for m in meth:
  assign=z[m+'_ids']
  stats[m]=dict(aligned=int((assign==u).sum()))
  blocks=[]
  for tsk in ('massive','intents'):
   d=label_rows('en',tsk,'train');cls=sorted(set(d.values()));k={c:i for i,c in enumerate(cls)}
   assert cls==list(z[tsk+'_classes'])
   T=np.eye(len(k),dtype='float32')
   target=T[[k[d[i]] for i in assign]]
   if m=='propagate':labels+=cls
   blocks.append(target)
  b.append(np.concatenate(blocks,1))
 Ytrain=np.concatenate(b,1)
 alpha=solve(K+.25*np.eye(len(K),dtype='float32'),Ytrain,assume_a='pos')
 scores=tf.transform(Y)@(C.T@alpha)
 for i,m in enumerate(meth):
  pack[m]=encode(alpha[:,i*78:(i+1)*78].astype('<f4'))
  for j,(task,start,stop) in enumerate([('massive',0,18),('intents',18,78)]):
   pred=scores[:,i*78+start:i*78+stop].argmax(1)
   truth=z[task+'_truth'];old=z[task+'_'+m];counts=(pred==truth).sum()
   assert np.array_equal(pred,old),(l,m,task,int((pred!=old).sum()))
   chk[m+'/'+task]=dict(replayed=len(pred),equal=int((pred==old).sum()),right=int(counts))
   stats[m][task]=dict(score=int(counts),oracle=int((z[task+'_oracle']==truth).sum()),lexical=int((z[task+'_lexical']==truth).sum()))
   predictions.append(pred.tolist())
 pack.update(labels=labels,stats=stats,test=len(Y))
 return pack,dict(texts=Y,predictions=predictions),chk
def run():
 files=[];audit={};snap={}
 Path('data').mkdir(exist_ok=True)
 for lang in DEMO:
  bundle,verify,checks=pack(lang);audit[lang]=checks;snap[lang]=verify
  payload=json.dumps(bundle,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
  files.append(lang+':'+payload)
  print(lang,len(payload),len(bundle['words']),audit[lang],flush=True)
 Path('data/demo_weights.js').write_text('const MODELS={'+','.join(files)+'};\n')
 Path('data/demo_check.json').write_text(json.dumps(snap,ensure_ascii=False,separators=(',',':')))
 (ROOT/'python_verification.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
if __name__=='__main__':run()
