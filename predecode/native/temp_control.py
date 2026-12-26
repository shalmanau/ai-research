"""One positive scalar calibrated to a fixed teacher. No labels and no token trajectory changes."""
import torch as t
import json
@t.no_grad()
def beta(y,z,iterations=32):
    # Optimize KL(softmax(y) || softmax(beta*z)), a convex one-dimensional objective.
    y=y.double();z=z.double();p=t.softmax(y,-1)
    target=(p*z).sum(-1).mean()
    a,b=.01,10.
    for i in range(iterations):
        v=.5*(a+b)
        estimated=(t.softmax(z*v,-1)*z).sum(-1).mean()
        if estimated>target:b=v
        else:a=v
    return .5*(a+b)
@t.no_grad()
def calibrate(m,u,rule,k=8):
    from schedule_fit import execute
    z,_=m.trajectory(u);truth=m.unembed(m.exit(z[-1]))
    a=z[3]*((k-3)/(m.L-3))
    for j in range(3,k):a=m.step(a,None,j)
    b=execute(m,z[0],rule)
    out={}
    for name,x in [('raw',z[k]),('analytical',a),('noise24',b)]:
        out[name]=beta(truth,m.unembed(m.exit(x)))
    return out
