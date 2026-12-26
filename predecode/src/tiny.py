if __name__=='__main__':
    t.set_num_threads(3)
    print(t.__version__, t.backends.cpu.get_cpu_capability(),flush=True)
    m=Decoder('tiny','cpu')
    measure(m,'learn',2048,2250,modes=())
    measure(m,'dev',600,2500)
    measure(m,'test',512,2500)
