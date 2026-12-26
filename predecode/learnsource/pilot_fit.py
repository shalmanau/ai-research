from model import *
def store(c,folder):
    m,s=fit(c)
    write_json(folder/(c.key()+'.json'),s)
    t.save(m.state_dict(),CACHE/(c.key()+'.pt'))
    print('cost',c.key(),s['cpu'],s['seconds'],s['peak_mib'],flush=True)
if __name__=='__main__':
    for a in ('clean','noise','jac'):
        store(Plan(arm=a),Path('pilot'))
    store(Plan(arm='clean',exposures=1024),Path('pilot'))
