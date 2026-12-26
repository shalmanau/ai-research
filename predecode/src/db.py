from compare import *
if __name__=='__main__':
    items={}
    for s,n in [('test',2048),('nq',1024),('nqs',1024)]:
        rows=examples(s,n)
        pred=load_generation(Path('data/specialist')/('db-'+s+'-extract.json.gz'),rows)
        a=trace(rows,pred,s)
        items[s]=save_trace('db',s,rows,dict(distil=a))
    items['both']=joined(items['nq'],items['nqs'])
    table=[r for item in items.values() for r in summary(item)]
    dump_csv('results/db.csv',table)
    print(table)
