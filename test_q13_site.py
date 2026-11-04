"""Browser integration checks for the generated offline report (local Chrome)."""
from pathlib import Path
import base64
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.request
import websocket

ROOT = Path(__file__).resolve().parent


def main():
    chrome = Path(os.environ.get('Q13_CHROME', r'C:\Program Files\Google\Chrome\Application\chrome.exe'))
    if not chrome.exists():
        raise RuntimeError('Set Q13_CHROME to a local Chrome executable.')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix='q13_browser_', ignore_cleanup_errors=True) as profile:
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        child = subprocess.Popen([str(chrome), '--headless=new', '--disable-gpu',
            '--no-first-run', '--no-default-browser-check', f'--remote-debugging-port={port}',
            f'--user-data-dir={profile}', 'about:blank'], stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, creationflags=flags)
        ws = None
        try:
            for _ in range(100):
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list', timeout=1) as response:
                        pages = json.load(response)
                    break
                except Exception:
                    time.sleep(.1)
            else:
                raise RuntimeError('Chrome debugging interface unavailable.')
            page = next(p for p in pages if p.get('type') == 'page' and p.get('url') == 'about:blank')
            ws = websocket.create_connection(page['webSocketDebuggerUrl'], suppress_origin=True, timeout=20)
            serial = 0
            errors = []
            def call(method, params=None):
                nonlocal serial
                serial += 1
                request = serial
                ws.send(json.dumps(dict(id=request, method=method, params=params or {})))
                while True:
                    result = json.loads(ws.recv())
                    if result.get('method') == 'Runtime.exceptionThrown':
                        errors.append(result)
                    if result.get('id') == request:
                        if 'error' in result:
                            raise RuntimeError(result['error'])
                        return result.get('result', {})
            def evaluate(expression):
                result = call('Runtime.evaluate', dict(expression=expression, returnByValue=True, awaitPromise=True))
                if 'exceptionDetails' in result:
                    raise RuntimeError(result['exceptionDetails'])
                return result['result'].get('value')
            call('Runtime.enable')
            call('Page.enable')
            call('Emulation.setDeviceMetricsOverride', dict(width=1360, height=1100, deviceScaleFactor=1, mobile=False))
            call('Page.navigate', dict(url=(ROOT/'q13_site/dist/index.html').as_uri()))
            for _ in range(150):
                if evaluate("document.readyState==='complete' && !!document.querySelector('#chart .main-svg')"):
                    break
                time.sleep(.1)
            else:
                print('Browser state:', evaluate("({url:location.href,title:document.title,body:document.body?.innerText.slice(0,500),plotly:typeof Plotly})"))
                raise RuntimeError('Plotly did not render. Browser exceptions: '+json.dumps(errors))
            assert 'Area 1' in evaluate("document.getElementById('answer').textContent")
            assert evaluate("document.querySelectorAll('#estimateRows tr').length") == 3
            assert evaluate("document.getElementById('chart').data.length") == 19
            for view in ['bins','neurons','segments','spectrum','timing','areas']:
                evaluate(f"view='{view}'; render();")
                assert evaluate("document.getElementById('chart').data.length") >= 3
                assert evaluate("document.getElementById('chart').data.every(t=>t.x.length>0)")
                print('Plot passed:', view)
            for variant in ['sqrt_trial_weighted','correlation_trial_weighted','counts_time_weighted',
                            'counts_500bins_time_weighted','counts_uncapped_trial_weighted','counts_trial_weighted']:
                evaluate(f"document.getElementById('variant').value='{variant}'; sync('variant');")
                assert evaluate("document.querySelectorAll('#estimateRows tr').length") == 3
            evaluate("document.getElementById('neurons').value='10'; sync('neurons');")
            assert evaluate("document.querySelector('#estimateRows tr td:last-child').textContent") == '14'
            evaluate("document.getElementById('bin').value='100'; sync('bin');")
            assert evaluate("document.getElementById('neurons').value") == '5'
            evaluate("document.getElementById('bin').value='20'; sync('bin');")
            evaluate("document.getElementById('segment').value='early'; sync('segment');")
            assert evaluate("document.querySelectorAll('#estimateRows tr').length") == 3
            evaluate("document.getElementById('segment').value='full'; sync('segment');")
            for href in evaluate("[...document.querySelectorAll('a[download]')].map(a=>a.getAttribute('href'))"):
                assert (ROOT/'q13_site/dist'/href).is_file(), href
            assert evaluate("document.getElementById('populationChart').data.length") == 19
            for mode in ['matched','curves','model','validation']:
                evaluate(f"document.getElementById('populationMode').value='{mode}'; renderPopulation();")
                assert evaluate("document.getElementById('populationChart').data.length") >= 3
                assert evaluate("document.getElementById('populationChart').data.every(t=>t.x.length>0)")
                print('Population plot passed:', mode)
            evaluate("document.getElementById('populationMode').value='curves'; document.getElementById('populationMouse').value='9'; renderPopulation();")
            assert evaluate("document.getElementById('populationChart').data.filter(t=>t.name.includes('observed')).map(t=>Math.max(...t.x))") == [52,32,49]
            evaluate("document.getElementById('populationMouse').value='all_18'; renderPopulation();")
            assert evaluate("document.getElementById('populationChart').data.every(t=>Math.max(...t.x)===5)")
            assert 'No pooled estimate' in evaluate("document.getElementById('populationStats').textContent")
            evaluate("document.getElementById('populationReference').value='5'; renderPopulation();")
            assert evaluate("document.querySelectorAll('#populationStats tbody tr').length") == 3
            evaluate("document.getElementById('populationMouse').value='eligible'; renderPopulation();")
            assert evaluate("document.getElementById('populationChart').data.every(t=>Math.max(...t.x)>5)")
            evaluate("document.getElementById('populationMode').value='model'; document.getElementById('populationReference').value='20'; renderPopulation();")
            assert evaluate("document.querySelectorAll('#populationStats tbody tr').length") == 3
            for width in [10,50,100,20]:
                evaluate(f"document.getElementById('populationBin').value='{width}'; renderPopulation();")
                assert evaluate("document.getElementById('populationChart').data.length") == 19
            evaluate("document.getElementById('population').scrollIntoView()")
            screenshot = call('Page.captureScreenshot', dict(format='png'))
            (ROOT/'q13_results/webpage_populations.png').write_bytes(base64.b64decode(screenshot['data']))
            evaluate('window.scrollTo(0,0)')
            screenshot = call('Page.captureScreenshot', dict(format='png'))
            (ROOT/'q13_results/webpage_desktop.png').write_bytes(base64.b64decode(screenshot['data']))
            call('Emulation.setDeviceMetricsOverride', dict(width=390, height=844, deviceScaleFactor=1, mobile=True))
            evaluate("window.dispatchEvent(new Event('resize'))")
            time.sleep(.5)
            assert evaluate('document.documentElement.scrollWidth <= window.innerWidth+1'), 'Mobile overflow'
            screenshot = call('Page.captureScreenshot', dict(format='png'))
            (ROOT/'q13_results/webpage_mobile.png').write_bytes(base64.b64decode(screenshot['data']))
            assert not errors, errors
            print('All plot, filter, download and mobile layout checks passed; no JS exceptions.')
        finally:
            if ws:
                ws.close()
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()


if __name__ == '__main__':
    main()
