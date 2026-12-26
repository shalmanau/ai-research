"""Descriptive geometry on the recorded 256 isolated IDs and one BOS, no text samples."""
from verify import CK,write,Path,np,load
import sys
ROOT=Path(__file__).resolve().parent
def summary(folder):
    rows=[]
    for tag in CK:
        src=folder/tag/f'ifm-{tag}.npz'
        if not src.is_file():continue
        with np.load(src,allow_pickle=False) as f:d={k:f[k].astype('d') for k in f}
        s,e,L=map(int,(d['start'],d['end'],d['L']))
        assert np.allclose(d['pre_mean'][-1],d['zmean'][0,1],rtol=1.e-6,atol=1.e-6)
        assert np.allclose((d['pre']**2).mean(-1),d['energy_mean'],rtol=1.e-6)
        def record(step,scale,h,n,cos=None):
            A=float((h*h).sum()/(n*n).mean())
            assert -1.e-6<=A<=1+1.e-6
            angle=np.rad2deg(np.arccos(np.clip(cos,-1,1))) if cos is not None else None
            rows.append(dict(model=tag,k=step,multiplier=scale,L=L,
                length_256=np.median(n[:-1]),bos_length=n[-1],mean_shared_energy_257=A,
                median_angle_256=np.median(angle[:-1]) if angle is not None else '',
                bos_angle=angle[-1] if angle is not None else ''))
        for step in range(s):record(step,1,d['pre_mean'][step],d['pre'][step])
        for i,scale in enumerate(d['scale']):
            for u in range(s,e+1):
                record(u,scale,d['zmean'][u-s,i],d['length'][u-s,i],d['cos'][u-s-1,i] if u>s else None)
        print(tag,[(r['k'],round(r['length_256']),round(r['mean_shared_energy_257'],6)) for r in rows if r['model']==tag and r['multiplier']==1.])
    write(ROOT/'ifm-angles.csv',rows)
if __name__=='__main__':
    d=Path(sys.argv[1])
    if not (d/'first.csv').is_file():d=d/'ifm_results'
    summary(d)
