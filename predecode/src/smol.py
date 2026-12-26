if __name__=='__main__':
    t.set_num_threads(3)
    print(t.__version__,t.backends.cpu.get_cpu_capability(),flush=True)
    m=Decoder('sm','cpu')
    measure(m,'dev',600,3600)
    measure(m,'test',2048,3600)
    measure(m,'learn',4096,3600,modes=())
