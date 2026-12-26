"""Role of the first-token radius as a time unit in an autonomous pre-normalized recurrence."""
import json,math,csv
from pathlib import Path
import numpy as np
def scalar(c,G):
    return float(c@G@c)
def make(path='reports/native/reduced/timer.json'):
    q=json.loads(Path(path).read_text())
    R=np.array(q['gram']);G=np.array(q['gate']);U=np.array(q['up'])
    d=q['D'];eps=q['epsilon']
    def field(c,j=None,e=eps):
        k=math.sqrt(max(0.,scalar(c,R))/d+e)
        g=G@c/k;v=U@c/k
        delta=np.r_[0.,v*g/(1.+np.exp(-np.clip(g,-700,700)))]
        if j==0:delta[5:]=0.
        if j==1:delta[1:5]=0.
        return delta
    def step(c,h,rule='ordered',e=eps):
        if rule=='ordered':
            u=c+h*field(c,0,e)
            return u+h*field(u,1,e)
        if rule=='euler':return c+h*field(c,None,e)
        if rule=='rk4':
            f=lambda x:field(x,None,e)
            k1=f(c);k2=f(c+.5*h*k1)
            k3=f(c+.5*h*k2);k4=f(c+h*k3)
            return c+h*(k1+2*k2+2*k3+k4)/6
        raise KeyError(rule)
    x=np.r_[1.,np.zeros(8)]
    for _ in range(2):x=step(x,1)
    return R,step,x,eps
def crossing(t,x,level):
    idx=np.flatnonzero(x<=level)
    if not len(idx):return np.nan
    i=idx[0]
    if i==0:return t[0]
    return t[i-1]+(t[i]-t[i-1])*(x[i-1]-level)/(x[i-1]-x[i])
def probe(R,step,x,e,q,method,window=16):
    t=np.arange(window*q+1)/q
    a=x.copy();r=[a]
    for _ in range(len(t)-1):a=step(a,1/q,method,e);r.append(a)
    A=np.stack(r)
    norm=np.sqrt(np.clip(((A@R)*A).sum(1),0,None))
    d=norm/norm[0]
    cos=(A@R)@x/norm/norm[0]
    local=((A[1:]@R)*A[:-1]).sum(1)/norm[1:]/norm[:-1]
    return dict(angle45=crossing(t,cos,math.sqrt(.5)),quarter=crossing(t,d,.25),
                min_rel=d.min(),min_time=t[d.argmin()],largest_turn=t[local.argmin()+1],
                turn_deg=np.arccos(local.min().clip(-1,1))*180/np.pi),A
def main():
    R,step,x,eps=make()
    rows=[]
    for rule in ('ordered','euler','rk4'):
        for q in (1,2,4,8,16,32,64,128,256):
            v,a=probe(R,step,x,eps,q,rule)
            alt,b=probe(R,step,x,eps/q**2,q,rule)
            # q-fold initial scaling with normal updates must match the corresponding q-fold fine discretization.
            y=q*x
            for i in range(1,len(a)):
                y=step(y,1.,rule,eps)
                if i<=q*3:assert np.allclose(y/q,b[i],atol=1.e-6,rtol=3.e-8)
            row=dict(order=rule,q=q,**v,scaled_angle=alt['angle45'],scaled_quarter=alt['quarter'])
            rows.append(row)
            print(rule,q,round(v['angle45'],4),round(v['quarter'],4),round(v['min_rel'],6),flush=True)
    with open('results/first-flow.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
