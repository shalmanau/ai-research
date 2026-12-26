if __name__=='__main__':
    t.set_num_threads(3)
    print(t.__version__,t.backends.cpu.get_cpu_capability(),flush=True)
    m=Decoder('q05','cpu')
    measure(m,'dev',600,3100)
    measure(m,'learn',6144,3100,modes=())
