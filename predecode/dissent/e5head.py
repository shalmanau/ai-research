"""Cross the matching mechanism with an E5 readout on exactly the same data."""
from e5matched import *
DEST=Path('results/e5head');DEST.mkdir(exist_ok=True,parents=True)
def runheads(l,A,classes):
 u,X=A.get(l,'train');test,T=A.get(l,'test')
 j,_,tasks=officialrows(l);assert np.array_equal(test,j)
 K=kernel(X@X.T,16)+.1*np.eye(len(X),dtype='float32')
 W=cho_factor(K)
 Q=kernel(T@X.T,16)
 for r in (1.,.8):
  name=l+'_'+str(r);z=np.load('results/official/'+name+'.npz');h=np.load(OUTM/(name+'.npz'))
  assert np.array_equal(z['test'],test) and np.array_equal(z['training'],u) and np.array_equal(h['training'],u)
  disk=dict(training=u,english=z['english'],test=test,fresh=h['fresh'])
  maps=dict(head_graph=z['propagate_ids'],head_assign=h['e5_assign_ids'],head_csls=h['e5_csls_ids'],head_oracle=u)
  if 'consensus_ids' in z.files:maps['head_consensus']=z['consensus_ids']
  V=np.concatenate([onehot(v,classes) for v in maps.values()],axis=1)
  values=Q@cho_solve(W,V)
  scores={k:split_scores(b) for k,b in zip(maps,np.split(values,len(maps),axis=1))}
  for k,v in maps.items():disk[k+'_ids']=v
  rows=score_rows(l,r,disk,tasks,scores)
  # The fully supervised reference has no corresponding retrieval problem.
  for row in rows:
   if row['method']=='head_oracle':
    for k in ('match_shared','match_correct','match_score'):row.pop(k,None)
  np.savez_compressed(DEST/(name+'.npz'),**disk)
  (DEST/(name+'.json')).write_text(json.dumps(rows,indent=2))
  print(name,{k:[round(q['score'],4) for q in rows if q['method']==k] for k in scores},flush=True)
if __name__=='__main__':
 A=Archive();classes=[x[1] for x in officialrows('de')[2]]
 for l in LANGS:runheads(l,A,classes)
