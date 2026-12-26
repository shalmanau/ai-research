"""Measure the exact range of copy-gate strengths yielding a correct top-1 answer."""
from mass import *
import csv

def gate_value(g,cap,mass,bias,threshold):
    if bias=='max':cal=t.full_like(g,cap)
    else:
        z=t.logit((g/cap).double().clamp(1e-12,1-1e-12))
        cal=t.sigmoid(z+float(bias))*cap
    if threshold>0:cal=cal*(mass/threshold).clamp_max(1)
    return cal

class Collector:
    def __init__(self,donor):self.d=donor;self.out=defaultdict(list)
    def __call__(self,name,model,p,x,y,dist,g,z,guard):
        if model.plan.source<0 or model.plan.kind=='fake':return
        dist=dist.double()
        dist/=dist.sum(-1,keepdim=True)
        py=p.gather(2,y[:,:,None]).squeeze(2)
        qy=(dist[:,:,:-1]*(x[:,None,:]==y[:,:,None])).sum(2)
        coef=qy-(1-dist[:,:,-1])*py
        row=dict(py=py,a=coef,g=g.double(),mass=p[:,:,self.d].sum(-1))
        if not guard:
            q=t.zeros_like(p).scatter_add_(2,x[:,None],dist[:,:,:-1])
            diff=p-py[:,:,None]
            slope=coef[:,:,None]-(q-(1-dist[:,:,-1:])*p)
            # Each token contributes one linear constraint slope*g >= diff.
            pos=t.where(slope>0,diff/slope,-t.inf).amax(2)
            neg=t.where(slope<0,diff/slope,t.inf).amin(2)
            ok=((slope!=0)|(diff<=0)).all(2)
            pos[~ok]=t.inf
            row.update(lo=pos,hi=neg)
            for lam in (.0,.2,.6,.85):
                pred=((1.-lam*(1-dist[:,:,-1:]))*p+lam*q).argmax(-1)
                asserted=(lam>=pos)&(lam<=neg)
                assert ((pred==y)==asserted).all()
        self.out[name].append(row)
    def result(self):
        return {k:{name:t.cat([r[name].flatten() for r in rows]) for name in rows[0]} for k,rows in self.out.items()}

def calibrate(models,results,folder):
    rows=[]
    for name in results['alias']:
        m=models[name][0]
        biases=[0.,1.5,3.,'max']
        if m.plan.kind=='raw':biases.append(m.center-1)
        if m.plan.kind=='center':biases.append(1-m.center)
        for bias in biases:
            for threshold in (0.,.03,.10,.30,.60):
                row=dict(name=name,bias=bias,threshold=threshold)
                for key in ('alias','clean','guard'):
                    r=results[key][name]
                    gate=gate_value(r['g'],m.plan.cap,r['mass'],bias,threshold)
                    cost=-(r['py']+gate*r['a']).log()
                    row[key+'_nll']=float(cost.mean())
                    row[key+'_cost']=float((cost+r['py'].log()).mean())
                    row[key+'_gate']=float(gate.mean())
                    if key!='guard':
                        ok=(gate>=r['lo'])&(gate<=r['hi'])
                        row[key]=float(ok.double().mean())
                rows.append(row)
    with open(folder/'calibration.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for name in results['alias']:
        eligible=[r for r in rows if r['name']==name and r['guard_cost']<=.02 and r['clean']>=.5234375-.02]
        if eligible:
            b=min(eligible,key=lambda r:(-r['alias'],-r['clean'],r['alias_nll']))
            print('best',name,b['bias'],b['threshold'],*[round(b[k],5) for k in ('alias','clean','guard_cost')],flush=True)

def dev():
    folder=Path('mass-dev')
    c=Core(21713)
    arms=[Mix('raw',1.),Mix('center',1.),Mix('global',1.),Mix('fake')]+[
        Mix(kind,cap) for cap in (.85,.95) for kind in ('target','uniform','global')]+[
        Mix(kind,.85,s) for s in (.1,-.1) for kind in ('global','target')]
    models,donor=prepare_models(c,arms,folder)
    results={}
    for key,which,alias in [('alias','dev',True),('clean','dev',False),('guard','guard_dev',False)]:
        collector=Collector(donor)
        measure_mass(c,models,donor,which,folder,alias,collector)
        results[key]=collector.result()
    calibrate(models,results,folder)
if __name__=='__main__':dev()
