#!/bin/sh
set -eu
export ZIG_GLOBAL_CACHE_DIR="$PWD/data/wasmtool/cache"
export ZIG_LOCAL_CACHE_DIR="$PWD/data/wasmtool/build"
export TMPDIR="$PWD/data/wasmtool/cache"
"$PWD/data/wasmtool/ziglang/zig" cc -target wasm32-freestanding -O3 -msimd128 -ffp-contract=off -fno-builtin -nostdlib -Wl,--no-entry -Wl,--export-memory -Wl,--strip-all -o Jdemo/engine.wasm Jdemo/engine.c
node -e 'const z=new WebAssembly.Module(require("fs").readFileSync("Jdemo/engine.wasm"));console.log(WebAssembly.Module.imports(z),WebAssembly.Module.exports(z))'
