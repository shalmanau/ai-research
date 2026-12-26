if __name__=='__main__':
    t.set_num_threads(3)
    print(t.__version__,t.backends.cpu.get_cpu_capability(),flush=True)
    m=Decoder('raw','cpu')
    measure(m,'dev',600,3000)
    measure(m,'test',512,3000)
    measure(m,'learn',1024,3000,modes=())
