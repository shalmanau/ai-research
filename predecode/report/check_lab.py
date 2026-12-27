"""Offline verification of actual visualizations and interaction paths in the lab."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import sys
root=Path('cache/lab-views');root.mkdir(exist_ok=True,parents=True)
fp=Path(sys.argv[1] if len(sys.argv)>1 else 'report/lab.html').resolve()
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--disable-dev-shm-usage','--disable-background-networking'])
    for width,height in [(1280,920),(390,844)]:
        page=browser.new_page(viewport=dict(width=width,height=height),device_scale_factor=1,locale='ru-RU')
        page.set_default_timeout(120000)
        errors=[];web=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.on('request',lambda r:web.append(r.url) if not r.url.startswith('file:') else None)
        page.set_content(fp.read_text(),timeout=120000)
        assert not errors,errors
        def snapshot(id):
            bounds=page.evaluate('''() => ({vw:window.innerWidth,sw:document.documentElement.scrollWidth,
                 visible:document.querySelector('.view:not([hidden]) h1').textContent})''')
            print(width,id,bounds,flush=True)
            assert bounds['sw']<=bounds['vw']+1,bounds
            page.screenshot(path=str(root/(id+str(width)+'.png')),animations='disabled')
            assert not errors,errors
        def go(tag):
            page.locator("nav a[href='#"+tag+"']").click()
            page.wait_for_function("() => stage==='"+tag+"'")
        if page.evaluate('stage')!='cpu':go('cpu')
        assert page.locator('#quality').inner_text().startswith('146')
        snapshot('cpu')
        page.click('[data-test=perm]')
        assert page.locator('#quality').inner_text().startswith('131')
        page.select_option('#source','perm05')
        assert page.locator('#quality').inner_text().startswith('146')
        page.click('[data-test=widen]')
        assert page.locator('#quality').inner_text().startswith('210')
        page.click('#inext')
        go('zero')
        assert page.locator('#quality').inner_text().startswith('328')
        page.select_option('#source','zero')
        page.click('[data-test=lead_residual]')
        assert page.locator('#quality').inner_text().startswith('869')
        page.click('#nextDiff')
        snapshot('zero')
        go('pairs')
        assert '№ 8' in page.locator('#partner').inner_text()
        page.click('#shuffle')
        assert '№ 8' not in page.locator('#partner').inner_text()
        page.click('[data-mode=exact]')
        assert page.locator('#pairValue').inner_text()=='0'
        page.click('[data-mode=clip]')
        snapshot('pairs')
        go('token')
        assert page.evaluate('paths.p.map(a=>a.length)')==[12,111,12]
        page.click('[data-s=boundary]')
        assert page.evaluate('paths.p.map(a=>a.length)')==[12,12,12]
        page.click('#bigCase')
        assert page.evaluate('paths.p.map(a=>a.length)')==[8,449,8]
        page.click('#stepNext')
        snapshot('token')
        go('tree')
        assert page.locator('#treeGraph g').count()==9
        page.evaluate("()=>{$('d').value=0;$('n').value=32;tree()}")
        assert page.locator('#treeHit').inner_text()=='100,00%'
        page.evaluate("()=>{$('d').value=34;$('n').value=12;tree()}")
        snapshot('tree')
        if page.locator('#futureTab').is_visible():
            go('future');snapshot('future')
            page.click('[data-local="1"]')
            assert not errors,errors
        if page.locator("nav a[href='#ghost']").count():
            go('ghost');snapshot('ghost')
            assert page.locator('#gAns0').inner_text()=="I don't think"
            assert page.locator('#gAns1').inner_text()=="I don't know"
            assert page.locator('#gGrid .flip').count()==20
            page.click('#gControl button:first-child')
            assert page.locator('#gAns0').inner_text()==page.locator('#gAns1').inner_text()
            page.click('[data-g="1"]')
            assert page.locator('#gGrid .flip').count()==0
            assert page.locator('#gAns0').inner_text()==page.locator('#gAns1').inner_text()
            page.click('#gNext')
            assert page.locator('#gAns0').inner_text()==page.locator('#gAns1').inner_text()
            page.click('[data-g="0"]')
            assert page.locator('#gAns0').inner_text()!=page.locator('#gAns1').inner_text()
        go('ghost')
        page.click('#many summary')
        assert page.locator('#manyChoices button').count()==32
        assert 'honest' in page.locator('#manyText').inner_text()
        page.locator('#manyChoices button',has_text='of').first.click()
        assert page.locator('#manyText').inner_text()==page.locator('#manyClean').inner_text()
        page.click('#many summary')
        go('mass')
        assert page.locator('#mTotal').inner_text()=='113,952%'
        snapshot('mass')
        page.click('[data-m="1"]')
        assert page.locator('#mTotal').inner_text()=='91,112%'
        page.click('[data-m="0"]')
        page.select_option('#mCase','1')
        assert page.locator('#mTotal').inner_text()=='102,502%'
        page.select_option('#mTerms','3')
        assert page.locator('#mTotal').inner_text()=='96,028%'
        page.click('[data-temp="3"]')
        assert '0.2' in page.locator('#mTrace').text_content()
        if page.evaluate('!!data.sampling'):
            go('sampling');snapshot('sampling')
            assert page.evaluate('data.sampling.length')==96
            z=page.locator('#sTotal').inner_text()
            assert z=='58,883%'
            page.select_option('#sEvent','wide')
            assert page.locator('#sTotal').inner_text()=='58,970%'
            page.select_option('#sEvent','offers')
            page.locator('#sSeek').press('End')
            assert page.locator('#sTotal').inner_text()!=z
            page.click('[data-s="1"]')
            z=page.locator('#sTotal').inner_text()
            page.click('#sReset')
            assert page.locator('#sTotal').inner_text()==z
            total=page.evaluate('''() => {
                let total=0;
                for(const a0 of data.sampling)for(const r of [a0,proposalEvent(a0)])for(let j=0;j<=100;j++)for (const a of [0,1]){
                    const x=stochasticEvent(r,j/100,a);
                    if(!(x.R>=0&&x.R<=1.00000000001&&x.accepted>=0&&x.accepted<=1.00000000001))throw Error('out of range');
                    total++
                }return total
            }''')
            assert total==38784
            print('sampler integrations',total)
        if page.evaluate('!!data.replay'):
            go('replay');snapshot('replay')
            assert page.locator('#rTiles button').count()==32
            assert page.locator('#rTiles .steady').count()<32
            page.click('#rTiles button:first-child')
            page.click('[data-r="2"]')
            assert page.locator('#rTiles .steady').count()==32
            assert page.locator('#rRatio').inner_text()=='1,0000×'
            page.select_option('#rDoc','95')
            assert page.locator('#rRatio').inner_text()=='1,0000×'
            page.click('[data-r="1"]')
            page.click('#rTiles button:last-child')
            assert '32' in page.locator('#rWhich').inner_text()
        if width>1000:
            checks=page.evaluate('''() => {
              let counter=0;
              for(const w of [3,4,8,10,16,24,32,48,64])for(const h of [2,8,12,16]){
                let [x,y]=table(w,h,'shift'),small=play(x,y,w,2),large=play(x,y,w+1,2),guard=play(x,y,w+1,2,true);
                if(small.length!==h||large.length!==1+w*(h-1)||guard.length!==h)throw Error([w,h]);
                for(const s of ['boundary','shift','clean'])for(const n of [1,2,8]){
                  [x,y]=table(w,h,s);const a=play(x,y,w,n),b=play(x,y,w+1,n,true),c=play(x,y,w+1,n);
                  if(b.length>a.length||b.some((z,i)=>z.b<a[i].b)||c.length>1+w*(a.length-1))throw Error([w,h,s,n]);
                  counter++;
                }
              }
              return counter
            }''')
            print('guard inequalities',checks,flush=True)
        if page.evaluate('!!data.peers'):
            go('peers')
            assert page.evaluate('data.peers.length')==2
            for z,n in enumerate([128,64]):
                page.select_option('#pModel',str(z))
                assert page.locator('#pMini button').count()==n
                assert page.locator('.pQueue .own').count()==2
                page.click('[data-p="1"]')
                assert page.locator('#pMini button.changed').count()>0
                page.click('#pNext')
                if z==0:snapshot('peers')
                page.click('[data-p="3"]')
                assert page.locator('#pMini button.changed').count()==0
                assert len(set(page.locator('.pText').all_text_contents()))==1
                page.locator('#pMini button').last.click()
                assert len(set(page.locator('.pText').all_text_contents()))==1
                if z==1:snapshot('peerfix')
        assert not errors and not web,(errors,web)
        page.close()
    browser.close();print('all checks passed')
