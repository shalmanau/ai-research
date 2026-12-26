"""Anonymous graph matching from the two sides' local E5 similarities."""
from latent_inputs import E5Graphs
from e5matched import *
from summarize import records
LROOT=Path('results/latent_e5');LHEAD=Path('results/latent_head')
for root in (LROOT,LHEAD):root.mkdir(exist_ok=True,parents=True)
def match_one(A,l,i,r):
 key=l+'_'+str(i)+'_'+str(r)
 p=LROOT/(key+'.json')
 if p.exists():return
 G,H,u,v=A.matrices(l,i,r)
 tic=time.process_time()
 P=latent(G,H,mode='squared')
 item=dict(source=u,target=v,pred_ids=v[P.argmax(1)],confidence=P.max(1))
 row=dict(language=l,cohort=i,overlap=r,seconds_cpu=time.process_time()-tic,**evaluate('latent',P,u,v,item))
 print(l,i,r,round(row['score'],4),round(row['seconds_cpu'],2),flush=True)
 np.savez_compressed(p.with_suffix('.npz'),**item)
 p.write_text(json.dumps([row],indent=2))
def heads(A,l,r):
 key=l+'_'+str(r)
 out=LHEAD/(key+'.json')
 if out.exists():return
 X,_,u,v=A.vectors(l,r)
 raw=[np.load(LROOT/(l+'_'+str(i)+'_'+str(r)+'.npz')) for i in range(3)]
 assert np.array_equal(u,np.concatenate([a['source'] for a in raw])) and np.array_equal(v,np.concatenate([a['target'] for a in raw]))
 pred=np.concatenate([a['pred_ids'] for a in raw])
 prior=np.load('results/official/'+key+'.npz')
 train,test,T=prep_text(l);rows=officialrows(l)[2]
 assert np.array_equal(test,prior['test']) and np.array_equal(test,A.z[l+'_test_ids'])
 classes=[a[1] for a in rows]
 W=onehot(pred,classes)
 tf,coef=fit([train[k] for k in u],W)
 char=tf.transform(T)@coef
 neural=model(X,A.z[l+'_test'],W,16,.1)
 disk=dict(training=u,english=v,test=test,fresh=~(prior['dupe_en']|prior['dupe_native']),latent_char_ids=pred,latent_head_ids=pred)
 vals=score_rows(l,r,disk,rows,dict(latent_char=split_scores(char),latent_head=split_scores(neural)))
 print('head',l,r,[round(z['score'],4) for z in vals],flush=True)
 np.savez_compressed(out.with_suffix('.npz'),**disk)
 out.write_text(json.dumps(vals,indent=2))
def summarize():
 matches=records('latent_e5');labels=records('latent_head')
 dump('latent_pairs',matches);dump('latent_readouts',labels)
 for r in (1.,.8):
  vals=[z for z in matches if z['overlap']==r]
  if vals:print('paired',r,len(vals),np.mean([z['score'] for z in vals]),flush=True)
  for task in TASKS:
   for m in ['latent_char','latent_head']:
    vals=[z for z in labels if z['overlap']==r and z['task']==task and z['method']==m]
    if vals:print('class',r,m,task,len(vals),np.mean([z['score'] for z in vals]),flush=True)
if __name__=='__main__':
 flags=sys.argv[1:] or ['match','heads']
 if 'match' in flags or 'heads' in flags:A=E5Graphs()
 if 'match' in flags:
  for r in (1.,.8):
   for i in range(3):
    for l in LANGS:match_one(A,l,i,r)
 if 'heads' in flags:
  for r in (1.,.8):
   for l in LANGS:heads(A,l,r)
 summarize()
