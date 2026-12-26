from retrieve import *
def distance(S):
 z=S-S.mean(0)-S.mean(1)[:,None]+S.mean()
 return z/np.std(z).clip(min=1e-8)
def cal(S,kind='rank'):
 if kind=='csls':return csls(S)
 if kind=='rank':return distance(S)
 if kind=='unit':return norm(norm(S).T).T * np.float32(math.sqrt(len(S)))
 if kind=='mad':
  x=S-S.mean(axis=0,keepdims=True)-S.mean(axis=1,keepdims=True)+S.mean()
  return x/np.sqrt((x.std(0)+1e-8)*(x.std(1,keepdims=True)+1e-8))
 return S
def sink(S,inv=1,nit=12):
 M=np.exp(((S-S.max(1,keepdims=True))*inv).clip(-50,0))
 for j in range(nit):
  M/=M.sum(0,keepdims=True);M/=M.sum(1,keepdims=True)
 return M
def graph(A,kind='bow',power=.5,neg=True,clean=True):
 if kind=='bow':
  z=spnorm(A.T.multiply((A.p.clip(min=.001))**(-power)))
  G=(z@z.T).toarray()
 elif kind=='tf':
  z=A.tf;G=(z@z.T).toarray()
 elif kind=='latent':
  z=pcos(A.tf@A.c)
  G=z@z.T
 elif kind=='mixed':
  G=graph(A,'bow',power,False,False)+graph(A,'latent',power,False,False)*.25
 if neg:G-=G.mean(1,keepdims=True)
 if clean:np.fill_diagonal(G,0)
 return norm(G.clip(min=0))
def base(A,B):
 X=A.T@A.E;Y=B.T@B.E
 yield 'raw',norm(X)@norm(Y).T
 yield 'center',pcos(X/np.maximum(A.L[:,None],1).astype('float32'))@pcos(Y/np.maximum(B.L[:,None],1).astype('float32')).T
 yield 'bm',lexical(A,B).astype('float32')
 yield 'tfidf',norm(A.tf@A.E)@norm(B.tf@B.E).T
 cent=pcos(A.tf@A.c)@pcos(B.tf@B.c).T
 yield 'tfcenter',cent
 C=A.c@B.c.T
 t1=matgram(A.tf,C.clip(min=0),B.tf); t2=matgram(A.tf,C.clip(min=0)**2,B.tf)
 yield 'p1',t1;yield 'p2',t2
 # center token similarity matrix on both document axes before interpolation
 pair=cal(cent)+cal(t1)+cal(t2)
 yield 'mix',pair
 yield 'scaled',cal(t1,'mad')+cal(t2,'mad')
 yield 'hmix',cal(cent,'mad')+cal(t1,'mad')+cal(t2,'mad')
def pilot():
 import sys
 m=Table(sys.argv[1] if len(sys.argv)>1 else 'q2')
 for lang in ('zh-CN','ru','de','ja','es','ar'):
  X,Y,iy,s=pair(lang,n=512)
  A=Side(m,X,'raw');B=Side(m,Y,'raw')
  print(lang,A.E.shape,B.E.shape,flush=True)
  def ev(k,S):
   p=stats(S,iy,True); print(k,np.round(p,3),flush=True)
  for k,S in base(A,B):
   ev(k,S)
  S=cal(S)
  P=sink(S,1)
  ev('sink',P);ev('csls',csls(S));ev('sink3',sink(S,3))
  for kind in ('tf','bow','latent','mixed'):
   G=graph(A,kind);H=graph(B,kind)
   R=G@P@H.T
   for beta in (.25,1,3):ev(kind+str(beta),S+beta*cal(R))
   Q=P
   for it in range(3):
    R=G@Q@H.T
    Q=sink(S+cal(R),1)
   ev(kind+'iter',Q)
if __name__=='__main__':pilot()
