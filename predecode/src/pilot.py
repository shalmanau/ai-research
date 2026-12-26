def pilot(tag,dev):
    m=Decoder(tag,dev)
    extract(m,'dev',4 if smoke else 600)
    if not smoke:extract(m,'learn',4096)
if __name__=='__main__':run_on_devices(pilot,['q05'] if smoke else ['q05','sm'])
