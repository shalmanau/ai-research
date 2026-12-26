from jobs import make
import sys
def pack(name):
    body="""import factor_bench as b
b.unit()
u=t.randn(4,4,223)
a=b.factor_extra.evaluate(u,t.arange(28),b.np.random.default_rng(41))
assert a[3].shape==(4,len(a[0]),4)
print('extra',a[0],flush=True)
if os.getenv('CHECK_ASSEMBLY'):
    print('factor package OK',flush=True)
else:
    getfiles('llama')
    if ng>=2:
        tasks([lambda d:b.run(OUT,d,'be'),lambda d:b.run(OUT,d,'ioi')])
    else:
        t.set_num_threads(3)
        for tag in ['be','ioi']: b.run(OUT,'cuda:0' if ng else 'cpu',tag)
"""
    make(name,body,'single knob knob_batch knob_model knob_curve binding choicedata choicefactor factor_bench factor_extra bk_blind')
if __name__=='__main__':pack(sys.argv[1])
