import asyncio, sys, os
from playwright.async_api import async_playwright
import os
ROOT=os.getcwd()
async def main():
    w=int(sys.argv[1]) if len(sys.argv)>1 else 1280; h=int(sys.argv[2]) if len(sys.argv)>2 else 800
    actions=sys.argv[3] if len(sys.argv)>3 else ''
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path=os.environ.get('CHROME_BIN'),args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'])
        pg=await b.new_page(viewport={'width':w,'height':h})
        logs=[]
        pg.on('console',lambda m: logs.append(m.text))
        pg.on('pageerror',lambda e: logs.append('ERR '+str(e)))
        async def route(r):
            u=r.request.url
            if 'cdn.jsdelivr.net' in u: await r.abort(); return
            if False:
                path=ROOT+'/node/node_modules/three/'+u.split('three@0.170.0/')[1]
                await r.fulfill(path=path, content_type='application/javascript')
            elif 'fonts.g' in u: await r.abort()
            else: await r.continue_()
        await pg.route('**/*',route)
        await pg.goto('http://localhost:8765/site/index.html'+(os.environ.get('HASH','')))
        await pg.wait_for_timeout(9000)
        for i,a in enumerate([x for x in actions.split(',') if x]):
            if a.startswith('click:'):
                await pg.evaluate(f"document.getElementById('{a[6:]}').click()"); await pg.wait_for_timeout(9000)
            elif a.startswith('zoom:'):
                await pg.mouse.move(w/2,h/2)
                for _ in range(int(a[5:])): await pg.mouse.wheel(0,-200); await pg.wait_for_timeout(120)
                await pg.wait_for_timeout(1500)
            elif a.startswith('js:'):
                await pg.evaluate(a[3:]); await pg.wait_for_timeout(6000)
            elif a.startswith('out:'):
                await pg.mouse.move(w/2,h/2)
                for _ in range(int(a[4:])): await pg.mouse.wheel(0,200); await pg.wait_for_timeout(120)
                await pg.wait_for_timeout(1500)
            elif a.startswith('drag:'):
                dx,dy=map(int,a[5:].split('/'))
                await pg.mouse.move(w/2,h/2); await pg.mouse.down(); await pg.mouse.move(w/2+dx,h/2+dy,steps=12); await pg.mouse.up(); await pg.wait_for_timeout(1500)
            elif a=='snap':
                await pg.screenshot(path=f'{ROOT}/out/shot_{i}.png', timeout=120000)
        await pg.screenshot(path=f'{ROOT}/out/shot.png', timeout=120000)
        print('\n'.join([l for l in logs if 'useProgram' not in l][:12])[:4000])
        await b.close()
asyncio.run(main())
