def extend(tag,dev):
    m=Decoder(tag,dev)
    measure(m,'dev',600)
    measure(m,'learn',3072,modes=())
if __name__=='__main__':run_on_devices(extend,['q15','sm17'])
