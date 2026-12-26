"""Small-scale development training in case the GPU queue is congested."""
from probe import *
from compare import *
def run():
    z='sm';root='data/local'
    for mode in ('att','all','last','mean','lm','exit'):
        xs=prepare(root,z,'learn',mode)
        ys=prepare(root,z,'dev',mode)
        net=fit(xs,epochs=15,verbose=0)
        store_net('results/small-'+mode+'.pt',net,mode)
        evaluate(predict(net,ys),ys,label='local 288 '+mode)
if __name__=='__main__':run()
