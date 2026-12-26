"""Small original SIMD matrix-vector/matrix-matrix kernel for the stand-alone decoder.

wasmtime is only used to assemble WebAssembly from text. The generated simulator
contains the kernel and no native toolchain or third-party JS code.
"""
from pathlib import Path
import math
def fold(rows):
    x=rows
    while len(x)>1:
        x=[f'(f32.add {x[i]} {x[i+1]})' for i in range(0,len(x),2)]
    return x[0]
def source(unroll=2):
    # Tiled in groups of four input rows and four/times unroll float lanes.
    c=['''(module
      (import "env" "mem" (memory 1))
      (func (export "linear") (param $x i32) (param $w i32) (param $y i32)
          (param $m i32) (param $n i32) (param $k i32)
          (local $i i32) (local $j i32) (local $k0 i32)
          (local $A i32) (local $B i32) (local $V v128)''']
    for i in range(4):
        for j in range(unroll):c.append(f'(local $s{i}{j} v128)')
    c+=['''(local.set $m (i32.shr_u (local.get $m) (i32.const 2)))
    (local.set $k (i32.shl (local.get $k) (i32.const 2)))
    (loop $outer
      (local.set $j (i32.const 0))
      (local.set $B (local.get $w))
      (loop $inner''']
    for i in range(4):
        for j in range(unroll):c.append(f'(local.set $s{i}{j} (v128.const f32x4 0 0 0 0))')
    c+=['''(local.set $A (local.get $x))
      (local.set $k0 (local.get $k))
      (loop $dot''']
    for j in range(unroll):
        c.append(f'(local.set $V (v128.load offset={16*j} (local.get $B)))')
        for i in range(4):
            addr='(local.get $A)' if not i else f'(i32.add (local.get $A) (i32.mul (local.get $k) (i32.const {i})))'
            c.append(f'(local.set $s{i}{j} (f32x4.add (local.get $s{i}{j}) (f32x4.mul (local.get $V) (v128.load offset={16*j} {addr}))))')
    c.append(f'''
      (local.set $A (i32.add (local.get $A) (i32.const {16*unroll})))
      (local.set $B (i32.add (local.get $B) (i32.const {16*unroll})))
      (br_if $dot (local.tee $k0 (i32.sub (local.get $k0) (i32.const {16*unroll}))))
      )''')
    for i in range(4):
        op=f'(local.get $s{i}0)'
        for j in range(1,unroll):op=f'(f32x4.add {op} (local.get $s{i}{j}))'
        c.append(f'(local.set $V {op})')
        value=fold([f'(f32x4.extract_lane {part} (local.get $V))' for part in range(4)])
        adr=f'(i32.add (local.get $y) (i32.mul (local.get $n) (i32.const {4*i})))'
        c.append(f'(f32.store {adr} {value})')
    c+=['''(local.set $y (i32.add (local.get $y) (i32.const 4)))
      (br_if $inner (i32.lt_u (local.tee $j (i32.add (local.get $j) (i32.const 1))) (local.get $n)))
      )
      (local.set $y (i32.add (local.get $y) (i32.mul (local.get $n) (i32.const 12))))
      (local.set $x (i32.add (local.get $x) (i32.mul (local.get $k) (i32.const 4))))
      (br_if $outer (local.tee $m (i32.sub (local.get $m) (i32.const 1))))
    )))''']
    return '\n'.join(c)
def build():
    import wasmtime
    blob=bytes(wasmtime.wat2wasm(source()))
    wasmtime.Module.validate(wasmtime.Engine(),blob)
    return blob
if __name__=='__main__':print('linear four-row SIMD',len(build()))
