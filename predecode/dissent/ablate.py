"""One-factor ablations with a fixed iteration budget."""
from blind import *
def changes(S,G,H):
 for mode in ('standard','no_center','power_one','global_scale','no_prior','no_init','rows_only'):
  def build(T):
   if mode!='no_center':T=center(T)
   if mode!='power_one':T=np.sign(T)*abs(T)**.75
   return norm(T)
  A=build(G);B=build(H)
  P=np.ones_like(G)/len(G) if mode=='no_init' else sink(S)
  for step in range(1,49 if mode=='standard' else 25):
   Z=A@P@B.T
   Q=distance(Z) if mode=='global_scale' else cal(Z,'mad')
   if mode!='no_prior':Q+=.5*S
   if mode=='rows_only':
    z=np.exp(((Q-Q.max(1,keepdims=True))*4).clip(-50,0))
    P=z/z.sum(1,keepdims=True)
   else:P=sink(Q,4)
   if mode=='standard':
    if step in (1,2,4,8,12,16,24,32,48):yield 'step'+str(step),P
   elif step==24:yield 'ablate_'+mode,P
