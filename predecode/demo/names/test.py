from pathlib import Path
import csv
from playwright.sync_api import sync_playwright
base=Path(__file__).resolve().parent
cache=base.parent.parent/'cache'/'names';cache.mkdir(parents=True,exist_ok=True)
with (base/'checks.csv').open() as f:check=list(csv.DictReader(f))
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--disable-gpu'])
    page=browser.new_page(viewport={'width':1270,'height':1000})
    page.set_default_timeout(120000)
    errors=[];web=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('request',lambda r:web.append(r.url) if r.url.startswith(('http:','https:')) else None)
    page.context.set_offline(True)
    page.set_content((base.parent/'names.html').read_text())
    page.locator('#lab').wait_for(state='visible')
    assert not errors,errors
    assert page.locator('#ok').inner_text()=='Верно 0 из 4'
    assert page.locator('#answer').inner_text()=='Оба имени на местах'
    page.screenshot(path=str(cache/'desktop.png'),full_page=True)
    stats=page.evaluate("""DATA.keys.map((key,i)=>{const a=summary(i,false),b=summary(i,true);return {
        key,direct:a.n,pairs:a.pair,pool:a.pool,quartet:a.four,raw:a.correct,soft:b.correct,hidden:a.surprise.length}})""")
    for row,js in zip(check,stats,strict=True):
        for k,v in js.items():assert str(v)==row[k],(k,v,row[k])
    print('compared 24 by 672 by 2 condition totals with independent NumPy. No discrepancy.',flush=True)
    for k in range(len(check)):
        page.locator('#mode').select_option(str(k))
        for mode in ('z','p'):
            page.locator('#read').select_option(mode)
            assert page.locator('#scores div:nth-child(2) strong').inner_text()==check[k]['raw' if mode=='z' else 'soft']+' / 672'
            assert page.locator('#matrix tr').count()==28
    page.locator('#reset').click()
    page.locator('#hide').click();assert page.locator('#truth').inner_text()=='закрыта'
    page.locator('#hide').click();assert page.locator('#truth').inner_text()!='закрыта'
    page.locator('#miss').click();assert page.locator('#answer').inner_text()!='Оба имени на местах'
    page.locator('#surprise').click();assert page.locator('#answer').inner_text()=='Оба имени на местах'
    page.locator('#reset').click();page.locator('#back').click();page.locator('#back').click()
    assert page.locator('#ix').input_value()=='672'
    page.locator('#next').click();assert page.locator('#ix').input_value()=='1'
    page.locator('#ix').fill('193');page.locator('#ix').press('Enter')
    assert page.locator('#ix').input_value()=='193'
    page.locator('#random').click()
    page.locator('#numbers').click()
    for w in [1920,1340,1024,901,851,640,576,446,390,370,360,330,320]:
        page.set_viewport_size({'width':w,'height':920})
        widths=page.evaluate('[document.body.scrollWidth,innerWidth]')
        assert widths[0]<=widths[1],widths
    page.set_viewport_size({'width':390,'height':930})
    page.locator('#reset').click()
    page.screenshot(path=str(cache/'mobile.png'),full_page=True)
    assert not web and not errors,(web,errors)
    print('13 responsive widths, 48 conditions, paging, visibility, random, direct input, error and success searches verified with network disabled')
    browser.close()
