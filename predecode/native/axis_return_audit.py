"""BR audit and autonomy summaries. No torch, network or text."""
import numpy as np
from pathlib import Path
import math,csv
from axis_audit import save
SOURCE=Path('reports/native/axis-return')
def angle(x,y):
    a=(x*y).sum(-1)
    n=np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)
    return np.rad2deg(np.arccos(np.clip(a/n.clip(1.e-12),-1.,1.)))
def report(tag):
    depth,steps,channel=(2,8,101) if tag=='muon' else (28,3,321)
    source=list(csv.DictReader(open(SOURCE/(tag+'-rebuild.csv'))))
    key=lambda r:(r['key'],int(r['offset']))
    assert len(set(map(key,source)))==len(source)
    raw={key(r):r for r in source}
    trajectories={}
    for path in sorted(SOURCE.glob(tag+'-rebuild-*.npz')):
        with np.load(path) as a:
            assert int(a['channel'])==channel
            for k,states,msg,span in zip(a['labels'],a['states'],a['kv'],a['span']):
                assert k not in trajectories
                trajectories[k]=(states.astype(float),msg.astype(float),int(span))
    ref,base,_=trajectories['round'];stepsum=[];layers=[]
    for label,(x,v,span) in trajectories.items():
        assert x.shape==(depth*steps+1,1536)
        assert v.shape==(depth*steps,2,384)
        distance=np.linalg.norm(v-base,axis=-1)/np.linalg.norm(base,axis=-1).clip(1.e-8)
        J=np.abs(x[:,channel]-ref[:,channel])/np.abs(ref[:,channel]).clip(1.e-8)
        A=angle(x,ref)
        applied=x[:-1,channel].copy();applied[:span]=0.
        ff=[];att=[];peak=[]
        for i in range(len(x)-1):
            row=raw[label,i];r=lambda k:float(row[k])
            ff.append(r('delta_ff'));att.append(r('delta_att'));peak.append(abs(r('topvalue')))
            assert int(row['reset'])==int(i<span)
            assert abs(float(row['angle'])-A[i+1])<.00005,(tag,label,i,r('angle'),A[i+1])
            assert abs(r('J')-J[i+1])<1.e-4*(1+J[i+1])
            assert np.allclose([r('key_rel'),r('value_rel')],distance[i],atol=.00002,rtol=.00002)
            assert r('input_component')==applied[i] and r('component')==x[i+1,channel]
            residual=applied[i]+ff[-1]+att[-1]-x[i+1,channel]
            assert abs(residual)<1.e-5*max(1.,abs(applied[i]),abs(ff[-1]),abs(att[-1]))
            if i<depth and label in ('round','one','minus','axis4','nearest','patch','bos'):
                layers.append(dict(model=tag,key=label,layer=i,j=channel,input=applied[i],
                   delta_att=att[-1],delta_ff=ff[-1],peak_unit=int(r('topunit')),peak_signed=r('topvalue'),
                   output=x[i+1,channel],reference=ref[i+1,channel],error=J[i+1],angle=A[i+1]))
        for z in range(steps):
            i=z*depth;j=i+depth
            f=sum(ff[i:j]);a=sum(att[i:j])
            hit=np.nonzero((J[i+1:j+1]<.1)&(A[i+1:j+1]<10))[0]
            vals=dict(model=tag,key=label,repetition=z+1,ff=f,att=a,absolute_ff=sum(map(abs,ff[i:j])),
                   absolute_att=sum(map(abs,att[i:j])),component=x[j,channel],reference=ref[j,channel],
                   relative=J[j],angle=A[j],condition=int(J[j]<.1 and A[j]<10),
                   n_meeting=len(hit),first=int(hit[0]) if len(hit) else '',peak=max(peak[i:j]),
                   k2=np.mean(distance[i:j,0]**2),v2=np.mean(distance[i:j,1]**2))
            stepsum.append(vals)
            if z==0 and label in ['minus','one','round','axis4','patch']:
                print(tag,label,'ΔMLP, Δatt, ratio, angle',np.round([f,a,J[j],A[j]],4),vals['condition'])
    assert trajectories['minus'][0][0,channel]==0.
    print(tag,'checked',len(trajectories)*steps*depth,'layer records')
    return stepsum,layers
if __name__=='__main__':
    a=[];b=[]
    for tag in ('muon','ouro'):
        x,y=report(tag);a+=x;b+=y
    save('br-steps',a);save('br-layers',b)
