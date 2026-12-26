"""Local equivalent of the batch script with one CPU thread in the shared environment."""
from batch import *
if __name__=='__main__':
    reader.dtype=t.float32;t.set_num_threads(1)
    one(sys.argv[1],sys.argv[2],teacher=sys.argv[3] if len(sys.argv)>3 else None)
