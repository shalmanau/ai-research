"""Pack or match two separate channel-correlation payloads. No fitted parameters.

Sender input is an NPY matrix, or a key in an NPZ archive for convenience.
Recipient inputs are two binary files with a pre-agreed format and dimension.
"""
from pathlib import Path
import argparse, json
import numpy as np
from channel_wire import encode,decode,cost,FORMATS
import repair_order
OPTIONS=[m for m in FORMATS if m not in ('raw8','mu8')]
def load_correlation(path,key):
 z=np.load(path,allow_pickle=False)
 if isinstance(z,np.ndarray):
  if key:raise ValueError('Specify --key for NPZ archives only')
  return repair_order.validate(z)
 with z as pack:
  if key not in pack:raise ValueError('Specify --key with the matrix name in the NPZ archive')
  return repair_order.validate(pack[key])
def read_wire(path,mode,n):
 size=cost(mode,n)
 if path.stat().st_size!=size:raise ValueError(f'Expected {size} bytes for {mode} with {n} channels')
 return decode(path.read_bytes(),mode,n)
def main():
 parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
 ops=parser.add_subparsers(dest='operation',required=True)
 pack=ops.add_parser('pack',help='Pack one correlation matrix')
 pack.add_argument('input',type=Path)
 pack.add_argument('--key',help='Matrix name in input NPZ')
 align=ops.add_parser('align',help='Read two payloads, infer target order and report diagnostic')
 align.add_argument('source',type=Path)
 align.add_argument('target',type=Path)
 align.add_argument('--channels',type=int,default=384)
 align.add_argument('--method',choices=['ratios','moment3'],default='ratios')
 for cmd in [pack,align]:
  cmd.add_argument('output',type=Path,help='New file, existing output will not be overwritten')
  cmd.add_argument('--codec',choices=OPTIONS,default='eig3_i8')
 args=parser.parse_args()
 if args.operation=='pack':
  K=load_correlation(args.input,args.key)
  payload=encode(K,args.codec)
  with args.output.open('xb') as f:f.write(payload)
  print(json.dumps(dict(bytes=len(payload),channels=len(K),codec=args.codec)))
 else:
  if args.channels<32:parser.error('At least 32 channels required')
  K,H=[read_wire(path,args.codec,args.channels) for path in (args.source,args.target)]
  if args.method=="moment3":
   import moment_order
   result=moment_order.align(K,H)
  else:result=repair_order.align(K,H,mode="ratios")
  with args.output.open('xb') as f:np.savez(f,**result)
  print(json.dumps({k:v for k,v in result.items() if k!='order'},indent=2))
  if not result['passes_assignment']:print('WARNING. Candidate failed the consistency check.')
if __name__=='__main__':main()
