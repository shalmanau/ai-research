from guard import race_live,packet
import sys
def run(dst,tag='ms'):
    race_live.compare=packet.compare
    race_live.live(dst,tag,32,4,96,0,'cpu',9500,1,.8)
if __name__=='__main__':run(*sys.argv[1:])
