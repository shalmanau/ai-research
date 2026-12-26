from noembed import *
from scipy.special import ndtri
def gaussian(U):
 Z=((rankdata(U,axis=0)-.5)/len(U)).astype('float32')
 return ndtri(Z)
def center(G):
 K=G-G.mean(1,keepdims=True)-G.mean(0)+G.mean()
 np.fill_diagonal(K,0)
 return K
def descriptor(G,L):
 # Return empirical ranks of non-local structural fingerprints, plus sentence lengths.
 n=len(G);L=np.array(L,dtype='float32')
 z=np.sort(G,axis=1)[:,::-1]
 cols=np.array([0,1,2,4,8,16,32,64,128])
 Y=[L[:,None],z[:,cols],z.mean(1,keepdims=True),z.std(1,keepdims=True),z[:,:8].mean(1,keepdims=True)]
 # local moments of centered similarity neighborhoods
 G=norm(center(G));A=G.copy()
 for j in range(2):
  A=G@A
  z=np.sort(A,axis=1)[:,::-1]
  Y.extend([z[:,cols],z.mean(1,keepdims=True),z.std(1,keepdims=True),np.diag(A)[:,None]])
 D=gaussian(np.concatenate(Y,1))
 return D
def local(G,D,k=12):
 G=norm(center(G))
 W=np.partition(G,-k,axis=1)[:,[-k]]
 M=np.where(G>=W,G,0)
 return gaussian(M@D)
def seeds(G,H,Lx,Ly):
 x,y=descriptor(G,Lx),descriptor(H,Ly)
 D=distance(x@y.T);E=distance(norm(x)@norm(y).T)
 L=distance(x[:,:1]@y[:,:1].T)
 q=local(G,x);r=local(H,y)
 F=distance(q@r.T)
 Vx=np.sort(G,axis=1);Vy=np.sort(H,axis=1)
 U=distance(Vx@Vy.T)
 return [distance(z) for z in [D+E+U,D+E+U+.5*F,D+E+U+.5*F+.5*L,D+E+.5*L,.5*D+E+L,L]]
def calc(S,G,H,nit=20,prior=.2,temp=3,pre=True,power=1.,defer=.0,centered=False,verbose=False,anneal=False,trace=None):
 if pre:G=center(G);H=center(H)
 if power!=1:
  G=np.sign(G)*abs(G)**power;H=np.sign(H)*abs(H)**power
 G=norm(G);H=norm(H)
 P=sink(S,1)
 for it in range(nit):
  c=temp if not anneal else temp*min(1,(it+2)/6)
  V=G@P@H.T;Q=cal(V,'mad')
  Q=Q+prior*S
  R=sink(Q,c)
  P=defer*P+(1-defer)*R
  if trace is not None:trace.append(P)
 return P
def graph_stats(P,iy):
 return round(float(np.mean(stats(P,iy))),3)
def pilot():
 for lang in ('de','ru','es','ar','zh-CN'):
  X,Y,iy,s=pair(lang,n=512)
  A=Side(Text(lang),X,'raw');B=Side(Text('en'),Y,'raw')
  G=graphx(A);H=graphx(B)
  a,b,c,d=s0(G,H,A,B)
  S=distance(a+b+c+.25*d)
  print(lang,'seed',flush=True)
  SS=[S]+seeds(G,H,A.L,B.L)
  for j,Z in enumerate(SS):
   gains=[graph_stats(sink(Z),iy)]
   for pre in (True,False):
    gains.append(graph_stats(calc(Z,G,H,nit=16,pre=pre),iy))
   print('init',j,gains,flush=True)
  for p in (1.,.75,1.33):
   for t in (2,4):
    gains=[graph_stats(calc(SS[3],G,H,nit=18,power=p,temp=t,prior=pr,anneal=False),iy) for pr in (.2,.5)]
    print('exp',p,t,gains,flush=True)
if __name__=='__main__':pilot()
