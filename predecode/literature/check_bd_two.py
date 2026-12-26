"""Two early anchors, tests on completely distinct first-token IDs."""
import hashlib
from pathlib import Path
import numpy as np
from check_bd_early import LEVELS,BASE,HERE,DATA,write


TEST=np.array([-24.,-19.375,BASE,6.4375,16.,24.])
H=np.arange(4,19)
POS=[LEVELS.index(v) for v in (-2.,2.)]


def anchor(z,w):
    assert z.shape[0]==2
    return .5*(z[0]+z[1])+.25*(z[1]-z[0])*w


def date(z,w,event,common=False):
    """First crossing, with no interpolation in time beyond integer horizons."""
    assert z.shape==(2,2)
    a=anchor(z[:,0],w)
    dz=(z[:,1]-z[:,0])/2
    slope=dz.mean() if common else anchor(dz,w)
    s=np.arange(4,19+int(event=="angle45"))
    point=a[:,None]+(s-4)*np.asarray(slope).reshape(-1,1)
    first=np.where((point<=0).any(1),np.maximum(4,4+(point<=0).argmax(1)-int(event=="angle45")),-1)
    assert np.all((first==-1)|((first>=4)&(first<=18)))
    return first


def tostatus(x):
    return (x[...,None]>0)&(x[...,None]<=H)


def median(x):
    active=x!=-2
    assert active.any(-1).all()
    above=(tostatus(x).sum(1)*2>=active.sum(-1,keepdims=True))
    return np.where(above.any(1),4+above.argmax(1),-1)


def generate(g,r,actual,w,event):
    # g,r {minus,plus} x {4,6} x 256. Actual used solely for time-only baseline.
    assert g.shape==r.shape==(2,2,256)
    def m(x,n=4):return np.median(x[:,:,:n],axis=-1)
    q=g*r
    control=median(actual)
    assert (control>0).all()
    direct=np.maximum(4,np.floor(anchor(control,w)+.5).astype("i"))
    return {"two-four":date(m(q),w,event),
            "gate-only":date(m(g),w,event),
            "radius-only":date(m(r),w,event),
            "common-slope":date(m(q),w,event,True),
            "constant":np.full(len(w),10-int(event=="angle45")),
            "dates":np.where(direct<=18,direct,-1),
            "two-one":date(m(q,1),w,event),
            "two-256":date(m(q,256),w,event)}


def summarize(tag,w,predicted,actual,event,agg,info,primary):
    valid=(actual!=-2)
    actual_med=median(actual)
    truth=tostatus(actual)
    group={"changed":w!=BASE, "half-seen":(w!=BASE)&(actual_med>0), "original":w==BASE}
    for key,p in predicted.items():
        scores=np.sum(tostatus(p)[:,None,:]!=truth,axis=-1)
        for i,v in enumerate(w):
            good=valid[i]
            er=scores[i,good]
            info.append(dict(dataset=tag,event=event,method=key,weight=v,n=int(good.sum()),observed=int((actual[i]>0).sum()),
                             median=actual_med[i],prediction=p[i],loss=er.mean(),exact=(er==0).mean(),within_one=(er<=1).mean()))
        for family,which in group.items():
            n=valid[which].sum(-1)
            assert np.all(n>0) and len(n)
            def mean(x):
                return np.mean(np.sum(x[which]*valid[which],axis=-1)/n)
            loss=mean(scores)
            agg.append(dict(dataset=tag,event=event,method=key,family=family,loss=loss,
                            exact=mean(scores==0),within_one=mean(scores<=1),n=int(n.sum()),nlevels=int(which.sum())))
            if tag=="reserved" and family=="changed" and key=="two-four":primary.append(float(loss))
            if family!="original" and tag=="reserved":
                print(tag,event,key,family,"loss/exact/within1",*(round(float(x),4) for x in (loss,mean(scores==0),mean(scores<=1))))
        if tag=="reserved" and key=="two-four":
            print("  actual medians",actual_med,"two-four",p)


def check():
    w=np.array([-4.,0.,4.])
    # z_s=10-s+w. Closed after 6, 10, 14 steps.
    assert np.array_equal(date(np.array([[4.,2.],[8.,6.]]),w,"gate"),[6,10,14])
    assert np.array_equal(date(np.array([[4.,2.],[8.,6.]]),w,"angle45"),[5,9,13])
    # For 19, there is no gate crossing but an angle crossing at 18.
    z=np.array([[15.,13.],[15.,13.]])
    assert np.array_equal(date(z,w,"gate"),[-1]*3)
    assert np.array_equal(date(z,w,"angle45",True),[18]*3)
    assert np.array_equal(median(np.array([[-1,-1,4,7],[-2,5,-1,-1]])),[7,-1])
    print("linear/terminal/sentinel tests passed")


def main():
    check()
    filename=DATA.with_name("splits.npz")
    with np.load(DATA,allow_pickle=False) as archive:
        assert archive["levels"].tolist()==list(LEVELS)
        source=archive["source"]
        g,r=[archive[k].astype("d")[POS][:,[3,5]] for k in ("g","norm")]
        event_data={e:archive[e] for e in ("gate","angle45")}
        assert source.shape==(256,)
    print("source SHA",hashlib.sha256(DATA.read_bytes()).hexdigest())
    print("anchor ID",list(map(int,source[:4])))
    print("A4,A6",np.median((g*r)[:,:,:4],axis=-1).tolist())
    public=[]
    for event in event_data:
        for i,v in enumerate(TEST):
            for key,arr in generate(g,r,event_data[event][POS],TEST,event).items():
                public.append(dict(event=event,method=key,weight=v,prediction=arr[i]))
    write(HERE/"bd-two-predictions.csv",public)
    if not filename.exists():
        print("saved forecasts before receiving new IDs")
        return
    print("reserve SHA",hashlib.sha256(filename.read_bytes()).hexdigest())
    with np.load(filename,allow_pickle=False) as archive:
        assert len(np.unique(np.r_[source,archive["source"]]))==272
        assert archive["source"].shape==(16,)
        assert archive["rel"].shape==(36,19,16) and np.all(archive["rel"][::6]==0)
        reserved={e:archive[e][::6] for e in event_data}
        assert all(x.shape==(6,16) for x in reserved.values())
        def first(x):return np.where(x.any(1),4+x.argmax(1),-1)
        gt=archive["g"][::6]
        assert np.array_equal(np.where(gt[:,2]>0,first(gt[:,3:]<=0),-2),reserved["gate"])
        assert np.array_equal(first(archive["cos"][::6]<=np.float32(np.sqrt(.5))),reserved["angle45"])
    agg=[];info=[];primary=[]
    for event,actual in event_data.items():
        controls=actual[POS]
        preds=generate(g,r,controls,TEST,event)
        summarize("reserved",TEST,preds,reserved[event],event,agg,info,primary)
        keep=np.abs(LEVELS)<=24
        w=np.array(LEVELS)[keep]
        preds=generate(g,r,controls,w,event)
        summarize("known",w,preds,actual[keep,4:],event,agg,info,primary)
    write(HERE/"bd-two-means.csv",agg)
    write(HERE/"bd-two-settings.csv",info)
    print("primary",primary)
    assert len(primary)==2
    print("prespecified transfer",max(primary)<1)


if __name__=="__main__":main()
