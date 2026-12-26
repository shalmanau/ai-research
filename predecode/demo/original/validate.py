"""Exercise the actual stand-alone laboratory. No server, browsing or model downloads."""
import os,sys,json
from build import reference
from pathlib import Path
from playwright.sync_api import sync_playwright
def validate(real=False):
    base=Path(__file__).resolve().parent
    dest=Path('cache/lab-views');dest.mkdir(parents=True,exist_ok=True)
    file=base.parent/'lab.html'
    weights=Path('cache/native/LoopLM-Llama3Arch-2x10-Muon').resolve()
    data=reference()
    with sync_playwright() as driver:
        browser=driver.chromium.launch(headless=True,executable_path='/usr/bin/chromium',
           args=['--no-sandbox','--disable-dev-shm-usage','--disable-extensions'])
        ctx=browser.new_context(viewport={'width':1340,'height':1000},offline=True)
        a=ctx.new_page();probs=[];requests=[]
        a.on('pageerror',lambda e:probs.append(str(e)))
        a.on('console',lambda msg:probs.append(msg.text) if msg.type=='error' else None)
        a.on('request',lambda r:requests.append(r.url) if r.url.startswith(('http://','https://')) else None)
        a.set_default_timeout(120000)
        try:a.goto(file.as_uri(),wait_until='load',timeout=12000)
        except Exception as e:
            print(str(e),flush=True)
            ctx.route('https://localhost/lab.html',lambda r:r.fulfill(content_type='text/html;charset=utf-8',body=file.read_bytes()))
            ctx.set_offline(False);a.goto('https://localhost/lab.html');ctx.set_offline(True)
            requests.remove('https://localhost/lab.html')
        print('origin',a.url.split('/')[:3],a.evaluate('isSecureContext'),probs,flush=True)
        def winners():
            return a.locator('.winner').all_text_contents()
        def knob(k):
            a.locator('#count').evaluate('(el,v)=>{el.value=v;el.dispatchEvent(new Event("input",{bubbles:true}))}',k)
        def check(wide):
            sizes=[1340,1024,870,760,731,590,480,412,375,350,320] if wide else [1340,375,320]
            for w in sizes:
                a.set_viewport_size(dict(width=w,height=970))
                a.evaluate("()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
                issue=a.evaluate("""()=>[document.documentElement.scrollWidth-window.innerWidth,
                [...document.querySelectorAll('button,.chance,.examples,.winner,.best,.prob,.fine,.tracklabel,.tag,.quote,.grid,.output,.card,.box,.tabs,.bar,.param,.lab,.plot,.wrap')].filter(e=>e.scrollWidth>e.clientWidth+1&&e.clientWidth>0).map(e=>[e.id,e.className,e.scrollWidth,e.clientWidth])]""")
                if w in (1340,375):a.screenshot(path=str(dest/(('open' if wide else 'load')+str(w)+'.png')),full_page=True)
                print('layout',w,issue,flush=True)
                assert issue==[0,[]],issue
            a.set_viewport_size(dict(width=1200,height=1000))
        assert winners()==['Saturn','Jupiter','Jupiter'],(winners(),probs)
        check(True)
        a.locator('[data-prompt="4"]').click();assert winners()==['cold','the','cold']
        a.locator('#next').click();a.locator('#prev').click();assert winners()==['cold','the','cold']
        count=a.evaluate("""()=>{let n=0;for(let i=0;i<24;i++){showState(i);for(let mode of ['faster','slower','lead','wait','weight','feedback','delay']){
             by('method').value=mode;modes();let low=+by('count').min,high=+by('count').max;
             for(let k=low;k<=high;k++){
                if(mode==='wait'&&k!==12)continue;
                by('count').value=k;update();
                let a=presets[i];let key=({weight:'weight@'+k,feedback:'feedback@'+k,delay:'delay@'+k,lead:'lead@'+k,wait:'wait1',faster:'beta3@'+k,slower:'beta-3@'+k})[mode];
                let keys=[String(k),key,'10'];let rows=[...document.querySelectorAll('.winner')];
                if(rows.length!==3||!rows.every((r,j)=>r.textContent===short(measured.gloss[a.scores[keys[j]].tops[0][0]])))throw Error('wrong row');
                n+=1;
              }}}return n;}""")
        print('seen all configurations',count,flush=True)
        assert count==936
        a.locator('#method').select_option('faster');a.locator('[data-prompt="3"]').click()
        a.locator('#own').click();check(False)
        a.locator('#pair').set_input_files([str(weights/'tokenizer.json')])
        assert 'вместе' in a.locator('#problem').text_content()
        if real:
            a.locator('#pair').set_input_files([str(weights/'tokenizer.json'),str(weights/'model.safetensors')],timeout=300000)
            def wait():
                a.locator('#pending').wait_for(state='hidden',timeout=420000)
                msg=a.locator('#problem').text_content()
                assert not msg,(msg,probs)
            wait();assert a.locator('#loaded').is_visible()
            print('verified weights',flush=True)
            outputs=[]
            for i,mode,key in [(3,'faster','beta3@8'),(12,'lead','lead@8'),(22,'wait','wait1'),(12,'weight','weight@8'),(12,'feedback','feedback@8'),(12,'delay','delay@12'),(3,'faster','beta3@8')]:
                a.locator('#phrase').fill(data['sentences'][i]['prompt'])
                a.locator('#method').select_option(mode)
                a.locator('#calculate').click();wait()
                k,raw,ms=a.evaluate('()=>[live.k,live.result.scores,live.ms]')
                err=0
                for pred,ref in zip(raw,['10',str(k),key]):
                    true=data['sentences'][i]['scores'][ref]
                    assert pred['tops'][0][0]==true['tops'][0][0]
                    err=max(err,abs(pred['tops'][0][1]-true['tops'][0][1]))
                assert err<.0001,err
                print('full browser',i,key,winners(),'max top prob diff',err,'ms',ms,flush=True)
                outputs.append(dict(i=i,key=key,winners=winners(),err=err,ms=ms))
                if i==3:a.screenshot(path=str(dest/'computed.png'),full_page=True)
            a.locator('#phrase').fill('x!'*100);a.locator('#calculate').click()
            a.locator('#pending').wait_for(state='hidden');assert 'токенов' in a.locator('#problem').text_content()
            a.locator('#release').click()
            Path('results/lab-chromium.json').write_text(json.dumps(outputs,indent=2,ensure_ascii=False)+'\n')
        print('network',requests,'errors',probs,flush=True)
        assert not requests and not probs
        browser.close()
if __name__=='__main__':validate('real' in sys.argv)
