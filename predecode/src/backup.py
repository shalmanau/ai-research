if __name__=='__main__':
    t.set_num_threads(3)
    print(t.__version__,t.backends.cpu.get_cpu_capability(),flush=True)
    m=Decoder('q05','cpu')
    measure(m,'test',2048,3200)
    measure(m,'nq',512,3200)
    measure(m,'nqs',512,3200)
