from refine import *
from scipy.stats import rankdata
import sys
class Text:
 def __init__(self,l,analyzer='sub',limit=None):
  self.l=l;self.analyzer=analyzer
 def encode(self,texts,mode):
  rows=[];d={}
  for s in texts:
   s=' '.join(re.sub(r'[^\w]+',' ',s.lower(),flags=re.UNICODE).split())
   if self.analyzer=='word':tokens=s.split()
   else:
    toks=[' '+w+' ' for w in s.split()]
    tokens=[w[j:j+c] for w in toks for c in range(2,5) for j in range(len(w)-c+1)]
    if self.analyzer=='mixed':tokens+=toks
   rows.append([d.setdefault(tok,len(d)) for tok in tokens])
  return rows
 def embs(self,ids):
  return np.zeros((len(ids),1),'float32')
def graphx(A,mode='tf'):
 z=A.tf
 if mode=='tf': z=A.tf
 if mode=='bow': z=spnorm(A.T)
 if mode=='sqrt': z=spnorm(A.T.multiply(np.sqrt(A.idf)))
 if mode=='lsi':z=A.tf
 G=(z@z.T).toarray()
 np.fill_diagonal(G,0)
 if mode=='lsi':
  E,Q=np.linalg.eigh(G)
  G=Q[:, -128:]@(Q[:, -128:]*np.sqrt(E[-128:].clip(min=0))).T
  np.fill_diagonal(G,0)
 return G
def standardize(U):
 Z=np.concatenate([rankdata(U,axis=0), rankdata(U**2,axis=0)],1).astype('float32')
 return (Z-Z.mean(0))/(Z.std(0)+1e-6)
def descriptors(G,A):
 D=np.sqrt(A.L.astype('float32')).reshape(-1,1)
 G1=G.copy()
 out=[D]
 for j in range(3):
  z=np.sort(G1,axis=1)[:,::-1]
  pos=np.array([0,2,6,14,30,62,126,254])
  out.extend([z[:,pos],z.mean(1,keepdims=True),z.std(1,keepdims=True)])
  G1=G1@G
 return standardize(np.concatenate(out,1))
def simplegraph(X,Y,k=12):
 gx,gy=(X/np.linalg.norm(X,axis=1,keepdims=True).clip(min=1e-6),Y/np.linalg.norm(Y,axis=1,keepdims=True).clip(min=1e-6))
 return gx@gy.T
def s0(G,H,A,B):
 F=descriptors(G,A)
 J=descriptors(H,B)
 U=simplegraph(F,J)
 V=-((F**2).sum(1,keepdims=True)+(J**2).sum(1)-2*F@J.T)
 W=-((np.sort(G,axis=1)**2).sum(1,keepdims=True)+(np.sort(H,axis=1)**2).sum(1)-2*np.sort(G,axis=1)@np.sort(H,axis=1).T)
 L=-(rankdata(A.L)[:,None]-rankdata(B.L)[None,:])**2
 return [distance(z).astype('float32') for z in [U,V,W,L]]
def propagate(S,G,H,iy,nit=12,weight=.25,temp=1,nn=0,detail=False,mask=None):
 p=sink(S,1)
 out=[]
 if nn:
  G=G*(G>=np.partition(G,-nn,axis=1)[:,[-nn]]);H=H*(H>=np.partition(H,-nn,axis=1)[:,[-nn]])
 if mask:
  G=G-G.mean(1,keepdims=True);H=H-H.mean(1,keepdims=True)
 G=norm(G);H=norm(H)
 for j in range(nit):
  R=G@p@H.T;R=cal(R,'mad')
  q=sink(weight*S+R,temp)
  p=q
  if j in (0,1,3,7,11,nit-1):out.append(round(np.mean(stats(p,iy)),3))
 return p,out
def pilot():
 for lang in ('zh-CN','ru','de','ja','es','ar'):
  X,Y,iy,s=pair(lang,n=512)
  for analyzer in ('sub','word'):
   A=Side(Text(lang,analyzer),X,'raw');B=Side(Text('en',analyzer),Y,'raw')
   print(lang,analyzer,flush=True)
   for mode in ('tf','sqrt','bow'):
    G=graphx(A,mode);H=graphx(B,mode)
    a,b,c,d=s0(G,H,A,B);S=distance(a+b+c+.25*d)
    print(mode,round(np.mean(stats(sink(S,1),iy)),3),end=' ')
    for nn in (0,12):
     for temp in (1,3):
      q,out=propagate(S,G,H,iy,weight=.2,temp=temp,nn=nn)
      print(nn,temp,out,end=' ',flush=True)
    print()
if __name__=='__main__':pilot()
