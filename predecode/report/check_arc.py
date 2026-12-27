"""Check both responsive layouts against the saved runs. Run from predecode/."""
import gzip,json
from pathlib import Path
from playwright.sync_api import sync_playwright
d=json.loads(gzip.decompress(Path('data/dolocal/do-69.json.gz').read_bytes()))
r={x['document']:x for x in d['runs']}
Path('cache/lab-views').mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--disable-dev-shm-usage','--disable-background-networking'])
    for width in (1280,390):
        page=browser.new_page(viewport=dict(width=width,height=890))
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda e:errors.append(e.url))
        page.set_content(Path('report/arc.html').read_text())
        for i,doc in enumerate([1461,746,1894]):
            page.select_option('#q',str(i))
            for flip in range(2):
                page.click(['#a','#b'][flip])
                assert page.locator('.peer.me').inner_text()==str(doc)
                assert page.locator('.peer.changed').count()==4
                assert page.evaluate('document.documentElement.scrollWidth')<=width
                for mode in ('local','base'):
                    state=r[doc]['arms'][mode+str(flip)]
                    assert page.locator('#'+mode+' .grade').inner_text()[0]==state['letter']
                    assert state['raw']['hash'][:16] in page.locator('#'+mode+' .hash').inner_text()
                    assert page.locator('#'+mode+' .win span').first.inner_text()==state['letter']
                assert not errors,errors
                print(width,doc,flip,'ok')
                if i==0 and flip==1:page.screenshot(path=f'cache/lab-views/arc-{width}.png',full_page=True)
        page.close()
    browser.close()
