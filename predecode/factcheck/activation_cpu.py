"""Measure U8 activation rounding and local projection error without labels or original FP32.

Only one instrumented pass per calibration batch. The control repeats the ordinary
U8 graph to detect possible instrumentation effects on the network outputs.
"""

from batch_engine import fetch, machine,batches
from batch_common import digest, checksum,TASK
from quant_common import reserve, encode_rows
from restore_u8 import Conversion

import gc
import gzip
import json
from pathlib import Path
import resource
import time

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

DEST=Path("cache/activation")


def inputs():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    rows=pq.ParquetFile(pa.BufferReader(fetch("dataset",False))).read(columns=TASK["fields"],use_threads=False).to_pylist()
    assert TASK["fields"]==["idx","question","sentence"]
    token=fetch("tokenizer",False)
    used=set(encode_rows(rows,token,"cal")[1]["ids"])
    extra=[r for r in reserve(rows)["cal"] if r["idx"] not in used]
    assert len(used)==128 and len(extra)==126
    tok=Tokenizer.from_str(token.decode())
    tok.no_padding()
    tok.enable_truncation(max_length=256)
    assert tok.token_to_id("[PAD]")==0
    items=[]
    for row in extra:
        e=tok.encode(row["question"],row["sentence"])
        assert 0<len(e.ids)==len(e.type_ids)<=256 and all(e.attention_mask)
        items.append((row["idx"],e.ids,e.type_ids,checksum(e.offsets),int(bool(e.overflowing))))
    chosen=sorted(items,key=lambda t:(len(t[1]),t[0]))[:64]
    info=dict(ids=[t[0] for t in chosen],lengths=[len(t[1]) for t in chosen],
              n_truncated=sum(t[4] for t in chosen),tokens_sha256=checksum(chosen))
    packets,layout=batches(chosen,info,"A",True)
    assert len(packets)==8 and max(layout["widths"])<=128
    return info,layout,packets


def session(blob):
    if hasattr(ort,"disable_telemetry_events"):
        ort.disable_telemetry_events()
    cfg=ort.SessionOptions()
    cfg.intra_op_num_threads=cfg.inter_op_num_threads=1
    cfg.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    cfg.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for target in ("inter_op","intra_op"):
        cfg.add_session_config_entry("session."+target+".allow_spinning","0")
    return ort.InferenceSession(blob,sess_options=cfg,providers=["CPUExecutionProvider"])


def prepare(factory):
    model=onnx.load_model_from_string(factory.blob)
    g=model.graph
    init={p.name:p for p in g.initializer}
    quantizers={node.input[0]:node for node in g.node if node.op_type=="DynamicQuantizeLinear"}
    assert len(g.output)==1 and g.output[0].name=="logits"
    exposed={"logits"}
    manifest=[]
    weights={}
    def expose(name,dtype):
        assert name not in exposed
        exposed.add(name)
        g.output.append(helper.make_tensor_value_info(name,dtype,None))

    for group,entries in zip(factory.groups,factory.entries,strict=True):
        if group["category"]!="constant": continue
        x=entries[0]["x"]
        assert all(e["x"]==x for e in entries)
        q,s,z=quantizers[x].output
        for key,dtype in [(x,onnx.TensorProto.FLOAT),(q,onnx.TensorProto.UINT8),
                           (s,onnx.TensorProto.FLOAT),(z,onnx.TensorProto.UINT8)]:
            expose(key,dtype)
        ys=[]
        for e in entries:
            y=e["out"]
            expose(y,onnx.TensorProto.FLOAT)
            ys.append(y)
            w,sw,zw=(numpy_helper.to_array(init[e[key]]).copy() for key in ("y","scale","zero"))
            assert w.dtype==zw.dtype==np.uint8 and sw.dtype==np.float32
            assert len(sw)==len(zw)==w.shape[1] and np.all(sw>0)
            weights[y]=(w,sw,zw)
        manifest.append(dict(index=group["index"],signature=group["signature"],
                             x=x,q=q,s=s,z=z,outputs=ys))
    assert len(manifest)==50 and len(weights)==74 and len(g.output)==275
    return model.SerializeToString(),manifest,weights


def sq(a):
    flat=a.reshape(-1)
    return float(np.sum(flat*flat,dtype=np.float64))


def rows(array,mask):
    if array.ndim==2:
        if len(array)==mask.size:
            return array[mask.reshape(-1)]
        assert len(array)==len(mask)
        return array
    if array.ndim==3 and array.shape[:2]==(len(mask),1):
        return array[:,0]
    assert array.ndim==3 and array.shape[:2]==mask.shape
    return array[mask]


def measure(group,arrays,weights,mask):
    origin,code=(arrays[group[k]] for k in ("x","q"))
    step=float(arrays[group["s"]].item())
    zero=int(arrays[group["z"]].item())
    assert step>0 and 0<=zero<=255 and code.dtype==np.uint8 and code.shape==origin.shape
    width=max(0.0,float(origin.max()))-min(0.0,float(origin.min()))
    grid_rel=abs(width-255*step)/width
    x=rows(origin,mask)
    u=rows(code,mask)
    xq=(u.astype(np.float32)-np.float32(zero))*np.float32(step)
    error=xq-x
    near=(x!=0)&(u==zero)
    stat=dict(index=group["index"],n=x.size,step=step,zero=zero,
              x2=sq(x),xerr2=sq(error),nonzero=int((x!=0).sum()),
              to_zero=int(near.sum()),zero2=sq(x[near]),range_rel=grid_rel,
              max_error_units=float(np.abs(error).max()/step),y2=0.,yerr2=0.,measured2=0.,replay2=0.)
    assert np.isfinite(x).all()
    for name in group["outputs"]:
        q,s,z=weights[name]
        w=(q.astype(np.float32)-z)*s
        y=rows(arrays[name],mask)
        star=x@w
        assert star.shape==y.shape
        stat["y2"]+=sq(star)
        stat["yerr2"]+=sq(y-star)
        stat["measured2"]+=sq(y)
        stat["replay2"]+=sq(y-xq@w)
    return stat


def execute():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    for path in ("activation_code.sha256","activation_plan.sha256","quant_code.sha256"):
        for line in Path(path).read_text().splitlines():
            sha,name=line.split()
            assert digest(Path(name).read_bytes())==sha
    start=time.monotonic()
    host=machine()
    info,layout,packets=inputs()
    factory=Conversion(fetch("u8",False))
    original_sha=digest(factory.blob)
    control=session(factory.blob)
    gold=[]
    for _,a in packets:
        gold.append(control.run(None,a)[0].copy())
    del control
    gc.collect()
    blob,manifest,weights=prepare(factory)
    probe_sha=digest(blob)
    del factory
    gc.collect()
    net=session(blob)
    del blob
    gc.collect()
    names=[v.name for v in net.get_outputs()]
    assert names[0]=="logits" and len(names)==275
    table=[]
    checks=[]
    for i,(_,a) in enumerate(packets):
        mask=a["attention_mask"].astype(bool)
        t=time.process_time()
        values=net.run(None,a)
        infer=time.process_time()-t
        arrays=dict(zip(names,values,strict=True))
        logits=arrays["logits"]
        assert logits.shape==gold[i].shape==(8,1) and np.isfinite(logits).all()
        t=time.process_time()
        table.extend(dict(packet=i,**measure(g,arrays,weights,mask)) for g in manifest)
        checks.append(dict(packet=i,changed=int(((logits>=0)!=(gold[i]>=0)).sum()),
                           max_delta=float(np.abs(logits-gold[i]).max()),inference_cpu=infer,
                           replay_cpu=time.process_time()-t))
        del arrays,values,logits
        print("Checked packet",i+1,"/ 8, peak MiB",round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),flush=True)
    assert len(table)==400
    result=dict(source_sha256=original_sha,probe_sha256=probe_sha,code_sha256=digest(Path("activation_cpu.py").read_bytes()),
                host=host,rows=info,layout=layout,measurements=table,checks=checks,
                elapsed=time.monotonic()-start,peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    DEST.mkdir(parents=True,exist_ok=True)
    dest=DEST/"measurement.json.gz"
    dest.write_bytes(gzip.compress(json.dumps(result,separators=(",",":"),sort_keys=True,allow_nan=False).encode(),mtime=0))
    print("Completed",digest(dest.read_bytes()),round(result["elapsed"],1),"s")


if __name__=="__main__":
    execute()
