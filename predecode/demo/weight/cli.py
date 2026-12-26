"""Build the small command-line distribution and verify its offline execution."""
from pathlib import Path
import tempfile,json,subprocess,sys,zipfile,hashlib
def build(out):
    preset=json.load(open('reports/native/knob-extra/plan.json'))['grid-24.0']
    file=Path('native/preset.json')
    file.write_text(json.dumps({'single':preset},indent=2)+'\n')
    files={f.name:f for f in [file,Path('native/knob_file.py'),Path('native/single_weight.py'),
                 Path('native/infer.py'),Path('demo/weight/APACHE-2.0.txt'),Path('results/cli-verify.csv'),Path('results/bc-disk.json')]}
    files['README.md']=Path('native/single_weight.md')
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        hashes=[]
        for key,p in files.items():
            body=p.read_bytes()
            info=zipfile.ZipInfo('OneWeightCLI/'+key,(2026,12,26,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,body)
            hashes.append(hashlib.sha256(body).hexdigest()+'  '+key)
        z.writestr('OneWeightCLI/SHA256SUMS','\n'.join(hashes)+'\n')
    print('archive',Path(out).stat().st_size,hashlib.sha256(Path(out).read_bytes()).hexdigest(),flush=True)
    with tempfile.TemporaryDirectory(dir='cache') as folder:
        folder=Path(folder)
        with zipfile.ZipFile(out) as z:
            assert z.testzip() is None
            z.extractall(folder)
        cwd=folder/'OneWeightCLI'
        for key,p in files.items():assert p.read_bytes()==(cwd/key).read_bytes()
        home=Path('cache/native/LoopLM-Llama3Arch-2x10-Muon').resolve()
        value=subprocess.check_output([sys.executable,'single_weight.py','--path',str(home),'--json','--tokens','4','--mode','all'],cwd=cwd)
        report=json.loads(value)
        sample=json.load(open('logs/cli-test'))
        for a,b in zip(report['experiments'],sample['experiments'],strict=True):
            for key in ('method','k','first','weight','ids','cache_bytes','tokens','continuation'):assert a[key]==b[key],key
            print(a['method'],a['first'][0],a['continuation'],flush=True)
        s=subprocess.check_output([sys.executable,'knob_file.py',str(home/'model.safetensors'),'preset.json'],cwd=cwd)
        patch=json.loads(s)
        assert patch['edited_sha256']==json.load(open('results/bc-disk.json'))[0]['edited_sha256']
        print('dry run',patch['offset'],patch['from_bytes'],patch['to_bytes'],'verified')
if __name__=='__main__':build(sys.argv[1])
