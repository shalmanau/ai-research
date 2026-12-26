from graph import *
def textgraph(texts,kind='standard'):
 clean=[' '.join(re.sub('[^\\w]+',' ',s.lower()).split()) for s in texts]
 if kind=='standard':a=Side(Text('x'),clean,'raw');return graphx(a),a.L
 def split(s,k):
  w=s.split(); q=[' '+t+' ' for t in w]
  if k=='w':return w
  if k=='w2':return w+[' '.join(t) for t in zip(w,w[1:])]
  if k=='m':return [t[i:i+n] for t in q for n in (2,3,4) for i in range(len(t)-n+1)]
  if k=='s':return [t[i:i+n] for t in q for n in (2,3,4,5,6) for i in range(len(t)-n+1)]
  if k=='x':return [s[i:i+n] for n in (1,2,3,4) for i in range(len(s)-n+1)]
  if k=='c':return [s[i:i+n] for n in (2,3,4,5) for i in range(len(s)-n+1)]
  if k=='b':return [s[i:i+n] for n in (2,3) for i in range(len(s)-n+1)]
  if k=='u':return [s[i:i+n] for n in (1,2) for i in range(len(s)-n+1)]
  if k=='r':return [t[:i] for t in w for i in (2,3,4,5,6) if len(t)>=i]
  if k=='d':return [z for t in w for z in (t[:4],t[-4:])]
  if k=='p':return [t[:3] for t in q]
 def mk(k):
  toks=[split(s,k) for s in clean];d={}
  ids=np.array([d.setdefault(tok,len(d)) for row in toks for tok in row],dtype='int32')
  L=np.array(list(map(len,toks)))
  mat=sparse.csr_matrix((np.ones(len(ids),'float32'),ids,np.cumsum([0]+L.tolist())),shape=(len(toks),len(d)))
  mat.sum_duplicates()
  df=np.diff(mat.tocsc().indptr).astype('float32');idf=np.log(len(clean)/df)
  z=spnorm(mat.multiply(idf));G=(z@z.T).toarray()
  np.fill_diagonal(G,0)
  return G
 comps=kind.split('+')
 return sum(mk(k) for k in comps)/len(comps),np.array(list(map(len,clean)))
def match(G,H,Lx,Ly,nit=24,pre=True,p=.75,prior=.5,t=4,trace=None):
 S=seeds(G,H,Lx,Ly)[2]
 return calc(S,G,H,nit,prior,t,pre,p,trace=trace)
def pilot():
 for lang in ('ru','de','es','ar','zh-CN'):
  X,Y,iy,s=pair(lang,n=512)
  for kind in ('standard','m','m+w','m+w+s','m+c','m+r','m+p','c','b','x','m+w+r+c'):
   G,Lx=textgraph(X,kind);H,Ly=textgraph(Y,kind)
   tr=[]
   Q=match(G,H,Lx,Ly,nit=24,trace=tr)
   print(lang,kind,round(np.corrcoef(G.flatten(),H[np.ix_(iy.argsort(),iy.argsort())].flatten())[0,1],3),[graph_stats(tr[j-1],iy) for j in (2,6,12,24)],flush=True)
if __name__=='__main__':pilot()
