"""One-station streaming reader for the selected EUPPBench v1.0 raw Zarr v2 chunks."""
from __future__ import annotations

import hashlib
import os
import json
from pathlib import Path

import numpy as np
from numcodecs import blosc, get_codec

blosc.set_nthreads(1)

ROOT=Path(os.environ.get("EUPPBENCH_ROOT","/workspace/research/local/euppbench"))
COUNTRIES=("austria","belgium","france","germany","netherlands")
SAMPLES=(0,1,357,358,364,365,366,729)
TEST=slice(365,730)
LEADS=slice(1,21)
EVENTS=("freeze","warm","cloud")


class Store:
    def __init__(self,root,country,forecast):
        prefix="ensemble_forecasts" if forecast else "forecasts_observations"
        self.path=root/f"stations_{prefix}_surface_{country}.zarr"
        self.hash=hashlib.sha256()
        contents=(self.path/".zmetadata").read_bytes()
        self.hash.update(contents)
        metadata=json.loads(contents)
        assert metadata["zarr_consolidated_format"]==1
        self.meta=metadata["metadata"]
        self.forecast=forecast
        self.station_ids=[int(self.chunk("station_id",str(i))[0])
                          for i in range(self.spec("station_id")["shape"][0])]
        assert len(set(self.station_ids))==len(self.station_ids)
        expected=np.arange(0.,126.,6.)
        np.testing.assert_array_equal(self.chunk("step","0"),expected)
        assert self.attr("step")["units"]=="hours"
        assert self.attr("time")["units"]=="seconds since 1970-01-01"
        assert self.spec("time")["shape"]==[730]
        for i in SAMPLES:
            value=np.datetime64(int(self.chunk("time",str(i))[0]),"s")
            expected=np.datetime64("2017-01-01T00:00:00")+np.timedelta64(i,"D")
            assert value==expected,(value,expected)
        if forecast:
            np.testing.assert_array_equal(self.chunk("number","0"),np.arange(51))
            assert self.attr("t2m")["units"]=="K"
            assert self.attr("tcc")["units"]=="(0 - 1)"

    def spec(self,name):
        return self.meta[name+"/.zarray"]

    def attr(self,name):
        return self.meta[name+"/.zattrs"]

    def chunk(self,name,address):
        spec=self.spec(name)
        assert spec["zarr_format"]==2 and spec["filters"] is None
        assert spec["order"] in ("C","F")
        content=(self.path/name/address).read_bytes()
        self.hash.update(f"{name}/{address}\n".encode())
        self.hash.update(content)
        decoded=get_codec(spec["compressor"]).decode(content)
        values=np.frombuffer(decoded,dtype=np.dtype(spec["dtype"]))
        return values.reshape(spec["chunks"],order=spec["order"])

    def values(self,field,sid):
        if field+"/.zarray" not in self.meta:
            assert field=="tcc" and not self.forecast
            return np.full((365,20),np.nan)
        attrs=self.attr(field)
        dims=attrs["_ARRAY_DIMENSIONS"]
        spec=self.spec(field)
        # Only station varies between chunks, prove this using metadata.
        for axis,dim in enumerate(dims):
            expected=1 if dim=="station_id" else spec["shape"][axis]
            assert spec["chunks"][axis]==expected
        station_index=self.station_ids.index(sid)
        address=".".join(str(station_index) if d=="station_id" else "0" for d in dims)
        cube=self.chunk(field,address)
        order=["time","step"]+(["number"] if self.forecast else [])
        assert set(dims)==set(order+["station_id"]+(["surface"] if self.forecast else []))
        axes=[dims.index(d) for d in order]+[i for i,d in enumerate(dims) if d not in order]
        normalized=cube.transpose(axes)
        assert np.prod(normalized.shape[len(order):])==1
        normalized=normalized.reshape(normalized.shape[:len(order)])
        if self.forecast:normalized=normalized.transpose(0,2,1) # date, member, horizon
        out=np.ascontiguousarray(normalized[TEST,...,LEADS],dtype=np.float64)
        assert out.shape==((365,51,20) if self.forecast else (365,20))
        sentinel=attrs.get("GRIB_missingValue")
        if sentinel is not None:out[out==sentinel]=np.nan
        out[~np.isfinite(out)]=np.nan
        finite=out[np.isfinite(out)]
        if len(finite):
            lower,upper=(180.,350.) if field=="t2m" else (-.001,1.001)
            assert lower<=finite.min()<=finite.max()<=upper,(field,finite.min(),finite.max())
        return out


def series(root=ROOT,metadata=None):
    seen=set()
    for country in COUNTRIES:
        fc=Store(root,country,True)
        ob=Store(root,country,False)
        assert set(fc.station_ids)==set(ob.station_ids)
        assert (("tcc/.zarray" in ob.meta) or country=="austria")
        assert not seen.intersection(fc.station_ids)
        seen.update(fc.station_ids)
        for sid in fc.station_ids:
            for field,items in (("t2m",(("freeze",np.less,273.15),("warm",np.greater,291.15))),
                                ("tcc",(("cloud",np.greater_equal,.875),))):
                x=fc.values(field,sid)
                z=ob.values(field,sid)
                valid=np.isfinite(x).all(axis=(1,2))
                observed=np.isfinite(z).all(axis=1)
                for name,op,threshold in items:
                    binary=op(x,threshold)
                    check=op(x.astype(np.float32),np.float32(threshold))
                    observed_binary=op(z,threshold)
                    flags=np.sum(binary!=check,axis=(1,2))
                    yield dict(country=country,station=sid,event=name,
                               day=np.flatnonzero(valid),forecast=np.ascontiguousarray(binary[valid],dtype=np.uint8),
                               observed=observed[valid],outcomes=np.ascontiguousarray(observed_binary[valid],dtype=np.uint8),
                               cutoff_bits=int(flags[valid].sum()),cutoff_rows=int((flags[valid]>0).sum()),
                               alternate=check[valid&(flags>0)],different=flags[valid]>0,
                               cloud_above_one=int((x>1).sum()) if field=="tcc" else 0,
                               omitted=int((~valid).sum()))
        if metadata is not None:
            metadata[country]=dict(stations=len(fc.station_ids),forecast_stream=fc.hash.hexdigest(),
                                   observation_stream=ob.hash.hexdigest(),same_order=fc.station_ids==ob.station_ids,
                                   station_cloud="tcc/.zarray" in ob.meta)


if __name__=="__main__":
    from collections import Counter
    counts=Counter()
    hashes={}
    for chunk in series(metadata=hashes):
        counts[chunk["country"],chunk["event"]]+=len(chunk["day"])
        counts["cutoff_bits"]+=chunk["cutoff_bits"]
        counts["cutoff_rows"]+=chunk["cutoff_rows"]
        counts["cloud_above_one"]+=chunk["cloud_above_one"]
        counts["observed"]+=chunk["observed"].sum()
        counts["omitted"]+=chunk["omitted"]
    print(counts)
    print(json.dumps(hashes))
