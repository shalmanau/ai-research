if __name__=='__main__':
    t.set_num_threads(3)
    print(t.__version__,t.backends.cpu.get_cpu_capability(),flush=True)
    m=Decoder('q05','cpu')
    measure(m,'sber',1024,3250)
    for code in ('ru','es','de','ar','zh'):
        measure(m,'x-'+code,512,3250)
