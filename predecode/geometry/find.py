import requests
for k in ['zalando-datasets/fashion_mnist','uoft-cs/cifar10','ufldl-stanford/svhn','tanganke/eurosat','google/speech_commands']:
    try:
        r=requests.get('https://huggingface.co/api/datasets/'+k,timeout=25)
        print(k,r.status_code)
        b=r.json()
        print(b.get('sha'),[x['rfilename'] for x in b['siblings'] if '.parquet' in x['rfilename']][:9],flush=True)
    except Exception as e:print(type(e).__name__)
