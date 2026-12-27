"""Per-task paired statistics. Number of API samples or languages never serves as replication n."""
from pathlib import Path
import numpy as np,sys,gzip,csv,hashlib,collections,io,os
from guard.edit_inputs import ROOT
def write(name,items):
    dst=Path('results')/(name+'.csv')
    with dst.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=items[0],lineterminator='\n');out.writeheader();out.writerows(items)
def get(name,part,file=None):
    if file is None:file=ROOT/f'{name}-{part}.csv'
    info={int(a['id']):a for a in csv.DictReader(open(ROOT/f'{name}-rows.csv')) if a['split']==part and int(a['n'])}
    data=collections.defaultdict(dict)
    for a in csv.DictReader(open(file)):
        i=int(a['id'])
        assert a['n']==info[i]['n'] and a['violation']=='0' and a['method'] not in data[i]
        data[i][a['method']]=[int(a[k]) for k in ('n','d','errors','c8','c16','c32')]
    assert set(data)==set(info)
    names=list(next(iter(data.values())))
    assert all(list(v)==names for v in data.values())
    tags=list(info.keys())
    matrix=np.asarray([[data[i][m] for m in names] for i in tags],np.int32)
    assert np.all(matrix[:,:,0]==matrix[:,0:1,0]) and np.all(matrix[:,:,1]==matrix[:,0:1,1])
    ix=names.index('strict')
    assert np.all(matrix[:,ix,2]*100<=529*matrix[:,ix,1])
    assert np.all(matrix[:,:,3:]>=np.ceil(matrix[:,:,0:1]/np.array([9,17,33])))
    return [info[i] for i in tags],matrix,names

def totals(t,a,keys,which,label,dataset):
    z=a[which];n=len(z);out=[]
    for i,k in enumerate(keys):
        x=z[:,i]
        mass=x.sum(0)
        out.append(dict(sample=label,dataset=dataset,n=n,method=k,tokens=mass[0],edits=mass[1],errors=mass[2],
                    c8=mass[3],c16=mass[4],c32=mass[5],avg16=mass[0]/mass[4],copy=int(sum(x[:,1]==0))))
    return out
def compare(z,keys,group,method,ref,w,bootstrap):
    a=z[:,keys.index(method),{8:3,16:4,32:5}[w]]
    b=z[:,keys.index(ref),{8:3,16:4,32:5}[w]]
    x=np.bincount(group,weights=a)
    y=np.bincount(group,weights=b)
    delta=100*(1-x/y)
    values=100*(1-(bootstrap@x)/(bootstrap@y))
    lo,hi=np.quantile(values,[.025,.975])
    return dict(method=method,ref=ref,width=w,n=len(a),groups=len(x),calls=int(x.sum()),baseline=int(y.sum()),
                saving=100*(1-x.sum()/y.sum()),lo=lo,hi=hi,mean_group=delta.mean(),wins=int((a<b).sum()),loss=int((a>b).sum()),
                groupwins=int((x<y).sum()),grouploss=int((x>y).sum()),worst=int((a-b).max()),best=int((a-b).min()))
def run(name,part,method='strict',extra=False):
    first=name+'-'+part
    meta,mat,keys=get(name,part)
    table=[];pairs=[]
    for code,ix in [('all',np.ones(len(meta),bool)),('unique',np.array([not int(r['dup']) for r in meta])),
                    ('edited',mat[:,0,1]>0)]:
        summary=totals(meta,mat,keys,ix,code,name);table.extend(summary)
        if code=='all':
            print(first,len(meta),'tokens',summary[0]['tokens'],'d',summary[0]['edits'])
            for e in summary:
                print('%9s  %8d  %7d %7d %7d  %.2f'%(e['method'],e['errors'],e['c8'],e['c16'],e['c32'],e['avg16']))
        if part=='dev':continue
        groups=np.unique([r['group'] for r,keep in zip(meta,ix) if keep],return_inverse=True)[1]
        m=len(set(groups))
        boot=np.random.default_rng(358383).multinomial(m,[1/m]*m,size=10000).astype(float)
        for k in set([method,'strict']):
            for ref in keys:
                if ref==k:continue
                for w in (8,16,32):
                    r=compare(mat[ix],keys,groups,k,ref,w,boot)
                    pairs.append(dict(sample=code,dataset=name,**r))
                    if w==16 and k==method and code=='all':print(' vs %-8s %.2f [%.2f %.2f]'%(ref,r['saving'],r['lo'],r['hi']))
    write('cq-'+first+'.total',table)
    if pairs:write('cq-'+first+'.paired',sorted(pairs,key=lambda u:tuple(str(a) for a in u.values())))
    detailed=[]
    for key in ('model','language'):
        for v in sorted(set(r[key] for r in meta)):
            sel=np.asarray([s[key]==v for s in meta])
            detailed.extend(totals(meta,mat,keys,sel,key+'/'+v,name))
    write('cq-'+first+'.groups',detailed)
    with gzip.GzipFile('results/cq-'+first+'.csv.gz',mode='wb',mtime=0) as g:
        out=io.StringIO()
        f=csv.writer(out,lineterminator='\n')
        f.writerow(['id','group','language','model','dup','n','d']+[m+'_'+n for m in keys for n in ('wrong','w8','w16','w32')])
        for a,b in zip(meta,mat):
            f.writerow([a[k] for k in ('id','group','language','model','dup','n')]+[b[0,1]]+list(b[:,2:].flatten()))
        g.write(out.getvalue().encode())
if __name__=='__main__':run(*sys.argv[1:])
