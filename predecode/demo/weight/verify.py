"""Verify the stored display plus browser-native BF16 passes, with network disabled after page load."""
from playwright.sync_api import sync_playwright
from pathlib import Path
import json,threading,shutil,sys,hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
C=Path(__file__).parent.resolve()
DEST=Path('cache/weight-views')
def check(packed=False,live=False,short=False):
    DEST.mkdir(parents=True,exist_ok=True)
    file=(Path('cache/weight/OneWeight.html') if packed else C.parent/'weight.html').resolve()
    src=Path('cache/native/LoopLM-Llama3Arch-2x10-Muon/model.safetensors').resolve()
    with file.open('rb') as f:print(file.name,hashlib.file_digest(f,'sha256').hexdigest(),flush=True)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path!='/lab.html':return self.send_error(404)
            self.send_response(200)
            self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Content-Length',str(file.stat().st_size))
            self.end_headers()
            with file.open('rb') as f:shutil.copyfileobj(f,self.wfile,1024*1024)
        def log_message(self,*a):pass
    with sync_playwright() as driver:
        browser=driver.chromium.launch(headless=True,executable_path='/usr/bin/chromium',
           args=['--no-sandbox','--disable-dev-shm-usage','--disable-extensions'])
        ctx=browser.new_context(viewport={'width':1340,'height':1000},offline=True)
        a=ctx.new_page();probs=[];requests=[]
        a.on('pageerror',lambda e:probs.append(str(e)))
        a.on('console',lambda msg:probs.append(msg.text) if msg.type=='error' else None)
        a.on('request',lambda r:requests.append(r.url) if r.url.startswith(('http://','https://')) else None)
        a.set_default_timeout(240000)
        try:a.goto(file.as_uri(),wait_until='load',timeout=90000)
        except Exception as e:
            print('local-file unavailable',str(e).splitlines()[0][:108])
            server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            url='http://127.0.0.1:'+str(server.server_port)+'/lab.html'
            ctx.set_offline(False)
            try:a.goto(url,wait_until='load',timeout=180000)
            finally:ctx.set_offline(True);server.shutdown();server.server_close();thread.join()
            requests.remove(url)
        assert not probs,probs
        print('origin',a.url.split('/')[0],a.evaluate('isSecureContext'),flush=True)
        assert a.evaluate('embedded')==packed
        def win():return a.locator('.winner').all_text_contents()
        def step(k):a.locator('[data-step="'+str(k)+'"]').click()
        def render(k):
            a.evaluate("window.scrollTo(0,0)")
            a.screenshot(path=str(DEST/(k+'.png')),full_page=True)
        assert win()==['Jack','Max','Max'],win()
        def width(w):
            a.set_viewport_size(dict(width=w,height=1050))
            assert a.evaluate('document.documentElement.scrollWidth')<=w,(w,a.evaluate('document.documentElement.scrollWidth'))
        if not packed:
            for w in [1340,1024,801,780,675,621,620,450,390,360,320]:
                width(w)
                if w in (1340,621,390,320):render('display'+str(w))
            width(1340)
            a.locator('[data-prompt="4"]').click()
            assert win()==['cold','the','cold'],win()
            a.locator('#next').click()
            assert a.locator('#item').input_value()=='5'
            a.locator('[data-w="2"]').click()
            for k in (7,11,12,8):
                step(k)
                assert a.locator('#k').text_content()==str(k)
            a.locator('#mechanism summary').click()
            a.locator('#reset').click()
            assert win()==['Jack','Max','Max']
            n=a.evaluate("""() => {
                let hits=0;
                for(let i=0;i<24;i++)for(let v=1;v<4;v++)for(let k=6;k<=12;k++){
                  by('item').value=i;setting=v;by('depth').value=k;draw();
                  const rows=data.prompts[i].rows;
                  const got=[...document.querySelectorAll('.winner')].map(e=>+e.dataset.token);
                  const want=[rows[0].top[k][0][0],rows[v].top[k][0][0],rows[0].top[10][0][0]];
                  if(String(got)!==String(want)||by('plot').querySelectorAll('circle').length!==19)throw Error([i,v,k]);
                  hits++;
                }
                reset();return hits;
            }""")
            assert n==504
            print('504 panels passed incl. all 672 prompt-weight-depth conditions',flush=True)
        a.locator('#live').click()
        for w in [1340,780,621,390,320]:width(w)
        width(1340)
        if not packed:
            a.locator('#start').click()
            assert 'Сначала' in a.locator('#status').text_content()
            a.locator('#source').set_input_files(str(C/'app.js'))
            a.locator('#start').click()
            a.wait_for_function('!busy')
            assert 'Размер не совпадает' in a.locator('#status').text_content(),a.locator('#status').text_content()
        if live:
            out=[]
            if not packed:a.locator('#source').set_input_files(str(src))
            def saved():
                a.wait_for_function('!busy')
                assert a.evaluate('!!result'),(a.locator('#status').text_content(),probs)
                record=a.evaluate('result')
                assert len(record['base']['angle'])==len(record['edited']['angle'])==12
                assert len(record['lex'])==28
                out.append(record)
                print(record['text'],record['edited']['weight'],win(),a.locator('#status').text_content()[:22],flush=True)
            a.locator('#start').click()
            saved()
            assert win()==['Jack','Max','Max'],win()
            render('worker'+str(int(packed)))
            for w in [390,320,650,1340]:width(w)
            a.locator('[data-set="0.49609375"]').click()
            a.locator('#compute').click()
            saved()
            assert out[-1]['base']==out[-1]['edited']
            if not short:
                a.locator('#pet').select_option('8')
                a.locator('#person').select_option('13')
                a.locator('[data-set="-19.375"]').click()
                a.locator('#compute').click()
                saved()
                assert out[-1]['edited']['weight']==-19.375 and 'daughter' in out[-1]['text']
                a.locator('#value').fill('32.125')
                a.locator('#compute').click()
                saved()
                assert out[-1]['edited']['weight']==32.
                step(11)
                a.locator('#static').click()
                step(8)
                assert win()==['Jack','Max','Max'],win()
            name='browser-weight-'+('packed' if packed else 'external')+'.json'
            (Path('results')/name).write_text(json.dumps(out,ensure_ascii=False))
        assert not probs,probs
        assert not requests,requests
        print('no external requests, no console or page errors',flush=True)
        ctx.close();browser.close()
if __name__=='__main__':check('packed' in sys.argv,'live' in sys.argv,'short' in sys.argv)
