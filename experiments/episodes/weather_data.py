"""Selective reader for the public EUPPBench v1.0 station archives in Zarr 2.

Run once to cache the two variables and a size/digest index. 'arrays' explicitly
selects a calendar split before any variable statistics or indicators are computed.
Official source and licensing information are in weather_protocol.md and the Intake
catalog, commit 73e53b0ccdd2d33927a508e8df071f0d5936e0f4.
"""
import argparse, csv, hashlib, json, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from numcodecs import get_codec
from numcodecs.blosc import set_nthreads
import requests

set_nthreads(1)
BASE=('https://object-store.os-api.cci1.ecmwf.int/'
      'eumetnet-postprocessing-benchmark-1st-phase-training-dataset/data/stations_data')
FC='ensemble_forecasts_surface'
OB='forecasts_observations_surface'
COUNTRIES=('austria','belgium','france','germany','netherlands')
FIELDS=('t2m','tcc')
CACHE=Path('local/euppbench')
TIMES=(0,1,357,358,364,365,366,729)
DATES=np.arange('2017-01-01','2019-01-01',dtype='datetime64[D]')
SPLITS={'dev':slice(0,358),'test':slice(365,730)}
http=threading.local()


def store(kind,country):
    return f'stations_{kind}_{country}.zarr'


def fetch(key):
    path=CACHE/key
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        if not hasattr(http,'session'):http.session=requests.Session()
        for attempt in range(5):
            try:
                r=http.session.get(BASE+'/'+key,timeout=60)
                if r.status_code==429:
                    time.sleep(int(r.headers.get('Retry-After','20')))
                    continue
                r.raise_for_status()
                if not r.content:raise ValueError('empty object '+key)
                tmp=path.with_suffix('.partial')
                tmp.write_bytes(r.content)
                tmp.replace(path)
                break
            except requests.RequestException:
                if attempt==4:raise
                time.sleep(2**attempt)
        if not path.exists():raise RuntimeError('missing '+key)
    buf=path.read_bytes()
    return key,len(buf),hashlib.sha256(buf).hexdigest()


def metadata(group):
    return json.loads((CACHE/group/'.zmetadata').read_bytes())['metadata']


def objects(country,limit=None):
    for kind in (FC,OB):
        group=store(kind,country)
        yield group+'/.zmetadata'
        m=metadata(group)
        n=m['station_id/.zarray']['shape'][0]
        if limit:n=min(n,limit)
        assert m['time/.zarray']['shape']==[730]
        assert m['step/.zarray']['shape']==[21]
        if kind==FC:yield group+'/number/0'
        yield group+'/step/0'
        for t in TIMES:yield f'{group}/time/{t}'
        for i in range(n):
            yield f'{group}/station_id/{i}'
            for val in FIELDS:
                if val+'/.zarray' not in m:continue
                suffix=f'{i}.0.0.0.0' if kind==FC else f'0.0.{i}'
                yield f'{group}/{val}/{suffix}'


def read(group,name,chunk,m):
    raw=(CACHE/group/name/str(chunk)).read_bytes()
    spec=m[name+'/.zarray']
    assert spec['compressor']['id']=='blosc'
    assert not spec['filters'] and spec['order']=='C'
    b=get_codec(spec['compressor']).decode(raw)
    return np.frombuffer(b,dtype=spec['dtype']).reshape(spec['chunks'])


def check(country,limit=None):
    maps=[]
    for kind in (FC,OB):
        group=store(kind,country)
        m=metadata(group)
        n=m['station_id/.zarray']['shape'][0]
        if limit:n=min(n,limit)
        np.testing.assert_array_equal(read(group,'step',0,m),np.arange(0,121,6))
        if kind==FC:
            np.testing.assert_array_equal(read(group,'number',0,m),np.arange(51))
        assert m['time/.zattrs']['units'].startswith('seconds since 1970-01-01')
        for t in TIMES:
            tick=read(group,'time',t,m).item()
            assert np.datetime64(int(tick),'s')==DATES[t],(t,np.datetime64(int(tick),'s'),DATES[t])
        ids=[int(read(group,'station_id',i,m).item()) for i in range(n)]
        assert len(set(ids))==n
        maps.append(dict(zip(ids,range(n))))
    assert maps[0].keys()==maps[1].keys(),(country,maps)
    return [(s,i,maps[1][s]) for s,i in maps[0].items()]


def arrays(country,split,limit=None):
    """Yield station ID, variable, (origins,51,20) forecasts and (origins,20) obs."""
    smap=check(country,limit)
    g=store(FC,country);o=store(OB,country)
    fm,om=metadata(g),metadata(o)
    which=SPLITS[split]
    for sid,idx,oid in smap:
        for field in FIELDS:
            if field+'/.zarray' not in fm:continue
            assert fm[field+'/.zattrs']['_ARRAY_DIMENSIONS']==['station_id','number','time','step','surface']
            a=read(g,field,f'{idx}.0.0.0.0',fm)[0,:,which,1:,0].transpose(1,0,2).astype('float64')
            assert a.shape==(len(DATES[which]),51,20)
            a[a==fm[field+'/.zattrs'].get('GRIB_missingValue',9999)]=np.nan
            if field+'/.zarray' in om:
                assert om[field+'/.zattrs']['_ARRAY_DIMENSIONS']==['time','step','station_id']
                b=read(o,field,f'0.0.{oid}',om)[which,1:,0].astype('float64')
                assert b.shape==(len(a),20)
            else:
                b=np.full((len(a),20),np.nan)
            yield sid,field,a,b


def acquire(countries,jobs,limit):
    records=[]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for country in countries:
            for kind in (FC,OB):fetch(store(kind,country)+'/.zmetadata')
            records.extend(pool.map(fetch,objects(country,limit)))
            print(country,len(records),'chunks',sum(r[1] for r in records)//10**6,'MB',flush=True)
    with (CACHE/'checksums.tsv').open('w',newline='') as f:
        w=csv.writer(f,delimiter='\t')
        w.writerow(('object','bytes','sha256'))
        w.writerows(sorted(records))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--countries',nargs='+',choices=COUNTRIES,default=COUNTRIES)
    p.add_argument('--limit',type=int)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--cached-only',action='store_true')
    a=p.parse_args()
    if not a.cached_only:acquire(a.countries,a.workers,a.limit)
    for country in a.countries:
        for sid,field,f,o in arrays(country,'dev',a.limit):
            print(country,sid,field,*(('n/a' if not np.isfinite(x).any() else
                (np.nanmin(x).item(),np.nanmax(x).item(),np.isfinite(x).sum().item())) for x in (f,o)))

