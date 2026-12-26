def evaluate(tag,dev):
    m=Decoder(tag,dev)
    for mode in ('greedy','constrained'):generate(m,'dev',4 if smoke else 600,mode)
if __name__=='__main__':run_on_devices(evaluate,['q05'] if smoke else ['q05','sm'])
