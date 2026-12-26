"""Offline cross-size browser and functional tests. Requires local Chromium and Playwright."""
from playwright.sync_api import sync_playwright
from pathlib import Path
import sys,json,time
def check(source,cache='cache/live-views'):
    dst=Path(cache);dst.mkdir(exist_ok=True,parents=True)
    file=Path(source).absolute()
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,executable_path='/usr/bin/chromium',args=['--disable-dev-shm-usage','--no-sandbox'])
        context=browser.new_context(viewport={'width':1340,'height':1000},offline=True)
        a=context.new_page();problems=[];requests=[]
        a.on('pageerror',lambda e:problems.append(str(e)))
        a.on('console',lambda msg:problems.append(msg.text) if msg.type=='error' else None)
        a.on('request',lambda r:requests.append(r.url) if r.url.startswith(('http://','https://')) else None)
        a.set_default_timeout(120000)
        a.set_content(file.read_text(),wait_until='load')
        def ready():
            a.locator('#output[aria-busy="false"]').wait_for(state="attached")
            assert a.locator('#alert').text_content()=='',(a.locator('#alert').text_content(),problems)
            assert a.locator('#two .chance').count()==10
            return a.evaluate('()=>[source.k,data.tv,data.x.argmax,data.y.argmax,model.fast,data.ms]')
        def knob(key,n):
            a.locator('#'+key).evaluate('(el,v)=>{el.value=v;el.dispatchEvent(new Event("input",{bubbles:true}))}',n)
        print('initial',ready(),flush=True)
        for width in [1340,1024,760,590,412,375,350,320]:
            a.set_viewport_size(dict(width=width,height=1000))
            a.evaluate("()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
            issue=a.evaluate("""()=>[document.documentElement.scrollWidth-window.innerWidth,
              [...document.querySelectorAll('button,.chance,.run,.sample,.fine,.tracklabel,.inspection,.pill,#fig,.results,.panel')].filter(e=>e.scrollWidth>e.clientWidth+1).map(e=>[e.id,e.className,e.scrollWidth,e.clientWidth])]""")
            print('size',width,issue,flush=True)
            assert issue==[0,[]],issue
            if width in (1340,375):a.screenshot(path=str(dst/(str(width)+'.png')),full_page=True)
        a.set_viewport_size(dict(width=1000,height=900));knob('hint',3);equal=ready();assert equal[1]==0 and equal[2]==equal[3]
        knob('passes',7);asym=ready();assert asym[1]>1.e-6
        knob('selectStep',5);assert a.locator('#readStep').text_content()=='5 / 7'
        a.locator('[data-sample="1"]').click();p1=ready()
        a.locator('#story').click()
        a.locator('#finishA').wait_for(state='visible')
        print('story',a.locator('#finishA').text_content(),a.locator('#finishB').text_content(),flush=True)
        a.emulate_media(color_scheme='dark')
        a.screenshot(path=str(dst/'different.png'),full_page=True)
        a.locator('#text').fill('<img src=x onerror=alert(1)> — hello!')
        a.locator('#text').press('Control+Enter');safe=ready()
        assert a.locator('img').count()==0
        a.locator('#text').fill('x!'*500)
        a.locator('#alert:not(:empty)').wait_for(state="visible")
        a.locator('#text').fill('Tom went back home')
        a.locator('#text').press('Control+Enter')
        reset=ready()
        print('equality',equal,'asymmetric',asym,'preset',p1,'untrusted',safe,'new',reset,flush=True)
        print('connections',requests,'errors',problems,flush=True)
        assert not requests and not problems
        browser.close()
if __name__=='__main__':check(*sys.argv[1:])
