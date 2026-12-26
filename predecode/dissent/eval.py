from net import *
from fetch import read
import argparse, csv
from scipy.stats import rankdata
import resource
rclasses=[' negative',' positive',' bad',' good',' sad',' happy',' terrible',' excellent',' disappointed',' satisfied',' poor',' great',' hated',' liked',' no',' yes']
cats=dict(alarm='alarm', audio='audio', calendar='calendar', cooking='food', datetime='time', email='email', general='general', iot='home', lists='list', music='music', news='news', play='play', qa='question',recommendation='restaurant',social='social', takeaway='delivery',transport='travel',weather='weather')
def get(task,lang,split,n,seed):
 data=read(task,lang,split)
 rng=np.random.default_rng(seed)
 if task=='review':
  texts=[];y=[];ids=[]
  for r in data:
   if r['label']==2: continue
   texts.append(r['text'].split('\n')[0]);y.append(r['label']);ids.append(r['id'])
  idx=np.concatenate([rng.choice(np.where(np.array(y)==k)[0],n//4,replace=False) for k in (0,1,3,4)])
  return [texts[i] for i in idx],np.array(y)[idx],[ids[i] for i in idx]
 idx=rng.choice(len(data),n,replace=False)
 return [data[i]['text'] for i in idx],np.array([list(cats).index(data[i]['label']) for i in idx]),[data[i]['id'] for i in idx]
def auc(x,y):
 pos=y>=3; neg=y<=1
 return (rankdata(x)[pos].mean()-(pos.sum()+1)/2)/neg.sum()
def evalscore(task,Y,y):
 if task=='review':
  Y=Y[:,1::2]-Y[:,::2]
  print('auroc mean7/polarity/polarity-unbiased acc',*(round(v,3) for v in (auc(Y[:,:7].mean(1),y),auc(Y[:,0],y),((Y[:,0]>0)==(y>=3)).mean(),((Y[:,0]>Y[:,0].mean())==(y>=3)).mean())), 'individual',np.round([auc(z,y) for z in Y.T],2))
 else:
  print('unadj / centered / z-normalized',(Y.argmax(1)==y).mean(),((Y-Y.mean(0)).argmax(1)==y).mean(),(((Y-Y.mean(0))/Y.std(0)).argmax(1)==y).mean())
def softmax_sparse(M):
 v,i=M.topk(256)
 n=t.arange(1,v.shape[1]+1).float(); c=v.cumsum(1)-1
 k=(v*n>c).sum(-1,True)
 tau=c.gather(1,k-1)/k
 return (v-tau).clamp(min=0),i
class Map(Align):
 def __init__(self):
  super().__init__()
  self.vecs=t.tensor([self.tv.get(self.st.id_to_token(i),-1) for i in range(len(self.ss))])
  self.tnorm=self.ta.norm(dim=-1).mean()
  self.asrc=self.ss[[self.sv[k] for k in self.shared]].float()
  self.atgt=self.ts[[self.tv[k] for k in self.shared]].float()
 def project(self,ids,method):
  if method in ('native','donor'):raise ValueError(method)
  matched=self.vecs[ids]
  Y=self.ts[matched.clamp(min=0)].float()
  select=t.where(matched<0)[0]; ids=ids[select]
  chunk=128 if method.startswith('omp') else 256
  E=self.sa; T=self.ta
  if method in ['ols','ridge','olsnorm']:
   dx=self.asrc-self.asrc.mean(0);dy=self.atgt-self.atgt.mean(0)
   P=t.linalg.solve(dx.T@dx+(.01 if method!='ridge' else .5)*t.eye(dx.shape[1]),dx.T@dy)
  if method.startswith('omp'):
   abc=int(method[3:]); a0=self.asrc; a1=self.atgt
  for s in range(0,len(ids),chunk):
   x=self.ss[ids[s:s+chunk]].float()
   if method in ('raw','center','ctx','top3','soft','softmax','new','div','unit','hf'):
    S=F.normalize(x)@F.normalize(E).T
    if method in ('center','ctx','div'): S=F.normalize(x-self.mu)@self.se.T
    z,d=S.topk(8)
    if method in ('raw','center'):
     R=T[d[:,0]]
    else:
     pw=t.softmax(z*(20 if method in ('top3','softmax') else 40),dim=-1)
     R=(T[d]*pw[...,None]).sum(1)
     if method not in ('softmax','hf'): R=F.normalize(R)*self.tnorm
   elif method in ('focus','focusnorm'):
    S=F.normalize(x)@F.normalize(self.asrc).T
    p,d=softmax_sparse(S)
    R=(p[...,None]*self.atgt[d]).sum(1)
    if method=='focusnorm':R=F.normalize(R)*self.tnorm
   elif method in ('ols','ridge','olsnorm'):
    R=(x-self.asrc.mean(0))@P+self.atgt.mean(0)
    if method=='olsnorm':R=F.normalize(R)*self.tnorm
   elif method.startswith('omp'):
    res=x.clone(); C=t.empty((len(x),abc),dtype=t.long)
    for j in range(abc):
     S=res@a0.T
     if j:S.scatter_(1,C[:,:j],float('-inf'))
     C[:,j]=S.argmax(1)
     A=a0[C[:,:j+1]]
     w=t.linalg.solve(A@A.transpose(1,2),A@x.unsqueeze(-1))
     res=x-(w*A).sum(1)
    R=(w*a1[C]).sum(1)
   else:raise KeyError(method)
   Y[select[s:s+chunk]]=R
  return Y
def main(task,lang,split,n,seed,methods,batch,out):
 path=Path(out);path.mkdir(exist_ok=True)
 tic=time.monotonic()
 xs,y,ids=get(task,lang,split,n,seed)
 pre,post,labels=('Review:', '\nSentiment:',rclasses) if task=='review' else ('Request:', '\nTopic:', [' '+w for w in cats.values()])
 st=tok(src); u=[st.encode(x).ids for x in xs];uni=t.tensor(sorted(set(sum(u,[]))))
 print(task,lang,split,len(xs),len(uni),flush=True)
 if any(method not in ('native','donor') for method in methods): alg=Map()
 else:alg=None
 model=None
 for method in methods:
  f=path/f'{task}_{lang}_{split}_{n}_{seed}_{method}.npz'
  if f.exists():
   print('replay',method,flush=True);evalscore(task,np.load(f)['scores'],y);continue
  modelpath=src if method=='donor' else dst
  if model is None or model.path!=modelpath:
   del model;model=Decoder(modelpath)
  prefix=model.emb(pre);suffix=model.emb(post)
  if method in ('native','donor'): inp=[model.emb(x) for x in xs]
  else:
   rep=alg.project(uni,method)
   inp=[rep[t.searchsorted(uni,t.tensor(z,dtype=t.long))] for z in u]
  X=[t.cat([prefix,i,suffix]) for i in inp]
  length=np.array(list(map(len,X)))
  print(method,'ts',round(time.monotonic()-tic,2),'tokens',sum(length),'memMB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
  Y=model.score(X,labels,batch).numpy()
  np.savez_compressed(f,scores=Y,labels=labels,y=y,ids=ids,length=length)
  evalscore(task,Y,y)
  print('elapsed',time.monotonic()-tic,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--task',default='review');p.add_argument('--lang',default='zh');p.add_argument('--split',default='validation')
 p.add_argument('--n',type=int,default=128);p.add_argument('--seed',type=int,default=441)
 p.add_argument('--methods',nargs='+',default=['native','raw','soft','focus','olsnorm','omp8','donor'])
 p.add_argument('--batch',type=int,default=256);p.add_argument('--out',default='results')
 main(**vars(p.parse_args()))
