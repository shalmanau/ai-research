"""Cross-model private CPU scripts. Autonomous and noisy selectors, plus a matched grid baseline."""
from jobs import make
import sys
def pack(name,section):
    assert section in ['top','rest','extra','all']
    body="""import multi_eval
os.environ['PURGE_TEMP']='1'
if os.getenv('CHECK_ASSEMBLY'):
    print('pack OK',flush=True)
else:
    t.set_num_threads(3)
    tags="""+{'top':"['2x10']+multi_eval.MAIN[:5]",'rest':"multi_eval.MAIN[5:]+['lee','lee4']",
        'extra':"multi_eval.OTHERS",'all':"['2x10']+multi_eval.MAIN+['lee','lee4']+multi_eval.OTHERS"}[section]+"""
    multi_eval.run(OUT,tags,dev='cuda:0' if ng else 'cpu')
"""
    make(name,body,'basepins family lee traverse rates scheduler_controls multidial multi_eval')
if __name__=='__main__':pack(*sys.argv[1:])
