// Exercise the built page with real Three.js geometry, camera and OrbitControls.
// Stub DOM, image decode and GPU only. Run with Node 18+ from the root.
import {readFileSync,existsSync} from 'node:fs';
import assert from 'node:assert/strict';
import vm from 'node:vm';
const read = path => readFileSync(path,'utf8');
const page = read(process.argv[2] || 'site/index.html');
const moduleCode = page.split('<script type="module">')[1].split('</script>')[0];
class Element extends EventTarget {
  constructor(id) {
    super();
    this.id = id;
    this.style = {};
    this.offsetWidth = 80;
    this.offsetHeight = 16;
    const classes = new Set(['on']);
    this.classList = {add:k=>classes.add(k),remove:k=>classes.delete(k),
      contains:k=>classes.has(k),toggle:(k,v)=>v?classes.add(k):classes.delete(k)};
  }
  click(){ this.dispatchEvent(new Event('click')); }
  getRootNode(){return document;}
  getContext(){return new Proxy({}, {get:(o,k)=>()=>({addColorStop(){}})});}
  appendChild(){}
  setPointerCapture(){}
  getBoundingClientRect(){return {width:390,height:844};}
}
const elements = new Map();
const document = Object.assign(new EventTarget(),{
  getElementById(id){
    if(!elements.has(id)) elements.set(id,new Element(id));
    return elements.get(id);
  },
  createElement:()=>new Element(),createTextNode:t=>t
});
const context=vm.createContext({
  document, window:Object.assign(new EventTarget(),{innerWidth:390,innerHeight:844}),
  location:{hash:''},performance,console,matchMedia:()=>({matches:true}),
  retryGlobe(){},requestAnimationFrame(){},assert,existsSync:p=>existsSync(p.split('?')[0]),Event,
  fakeRenderer:{setPixelRatio(){},setSize(){},setClearColor(){},render(scene,camera){camera.updateMatrixWorld();}}
});
if(page.includes('<script src="three.js">'))
  vm.runInContext(read('out/three_inline.js'),context);
new vm.Script(moduleCode);
vm.runInContext(moduleCode.slice(0,moduleCode.lastIndexOf('(async () => {'))
  .replace(/const renderer = gpu .*.*;/,'const renderer = fakeRenderer;')+`
assert.equal(files.length,6);
assert.equal(Object.keys(TEX).length,34);
$('bMaw').click();assert(camera.position.clone().normalize().dot(U.uMaw.value)>.999999);
$('bScar').click();assert(camera.position.clone().normalize().dot(labels.find(l=>l.name==='The Great Scar').p)>.999999);
$('bHighlands').click();assert(camera.position.length()>1.5);
for(const url of Object.values(TEX)) assert(url.startsWith('data:image/') || existsSync('site/'+url),url.slice(0,80));
assert.equal(labels.length,90);
assert.equal(PIL.length,944);
const finish = () => {
  for(let i=0;anim && i<5;i++){anim.t0-=5000;frame();}
  assert.equal(anim,null);
  assert(Number.isFinite(camera.position.length()));
};
$('bHome').click();finish();assert.equal(mode,'globe');
assert.equal(geo.attributes.position.count,769*385);
labels.find(l=>l.name==='The Stone Forest').el.click();finish();assert.equal(mode,'tree');
$('bBack').click();finish();assert.equal(mode,'globe');
labels.find(l=>l.name==='Lyse').el.click();finish();
assert.equal(mode,'globe');
assert(Math.abs(camera.position.length()-1.12)<.001);
assert(document.getElementById('viewer').classList.contains('open'));
assert.equal(CITY_MAPS.Lyse,'maps/lyse.jpg');
assert(existsSync('site/maps/lyse.jpg'));
assert.equal(CITY_MAPS.Tobarwen,'maps/tobarwen.jpg');
assert(existsSync('site/maps/tobarwen.jpg'));
console.log('Globe assets, home, Stone Forest, and Lyse city map passed');
`,context);
