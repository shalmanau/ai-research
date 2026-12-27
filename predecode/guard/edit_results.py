"""Cross-fitted development and full toolkit comparison. One group per source task."""
from guard.edit_eval import ROOT,get,write,compare,totals
import numpy as np,csv,sys,gzip,io
def join(name,part):
    meta,z,keys=get(name,part)
    table={}
    for r in csv.DictReader(open(ROOT/f'{name}-{part}-route.csv')):
        i=int(r['id'])
        dest=table.setdefault(i,{})
        for l in ('c','g'):
            label=('paid_' if l=='g' else 'free_')+r['method']
            assert label not in dest
            dest[label]=[int(r[k]) for k in ('n','d','errors',l+'8',l+'16',l+'32')]
            if l=='g':dest[label][2]=-1
    assert len(table)==len(z)
    codes=list(next(iter(table.values())))
    more=np.array([[table[int(r['id'])][m] for m in codes] for r in meta],np.int32)
    assert np.all(more[:,:,:2]==z[:,0:1,:2])
    return meta,np.concatenate((z,more),axis=1),keys+codes

def main(name,part,method='paid_learn2',strong='free_backoff'):
    meta,z,keys=join(name,part)
    label=name+'-'+part
    table=[];pairs=[]
    for group,mask in [('all',np.ones(len(meta),bool)),('unique',np.array([not int(r['dup']) for r in meta])),
                       ('edited',z[:,0,1]>0),('near',z[:,0,1]<=.05*z[:,0,0])]:
        if not mask.sum():continue
        summary=totals(meta,z,keys,mask,group,name)
        for t in summary:
            if t['errors']<0:t['errors']=''
        table.extend(summary)
        if group=='all':
            for t in sorted(summary,key=lambda r:r['c16'])[:28]:
                print('%16s  %7d %7d %7d %.2f'%(t['method'],t['c8'],t['c16'],t['c32'],t['avg16']))
        if part=='dev':continue
        gids=np.unique([r['group'] for r,take in zip(meta,mask) if take],return_inverse=True)[1]
        m=len(set(gids));boot=np.random.default_rng(358383).multinomial(m,[1/m]*m,size=10000).astype(float)
        for ref in keys:
            if method==ref:continue
            for w in (8,16,32):
                rec=compare(z[mask],keys,gids,method,ref,w,boot)
                pairs.append(dict(sample=group,dataset=name,**rec))
                if group=='all' and w==16 and ref in (strong,method.replace('paid_','free_'),'last','first','free_suffix'):
                    print('   vs %-18s %.2f [%.2f %.2f]'%(ref,rec['saving'],rec['lo'],rec['hi']))
    write('cr-'+label+'.total',table)
    if pairs:write('cr-'+label+'.paired',pairs)
    with gzip.GzipFile('results/cr-'+label+'.csv.gz',mode='wb',mtime=0) as f:
        f.write((ROOT/f'{label}-route.csv').read_bytes())
if __name__=='__main__':main(*sys.argv[1:])
