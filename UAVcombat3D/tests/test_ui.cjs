// UI logic smoke test with a minimal DOM adapter; not a browser layout test.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const base=path.resolve(__dirname,'../uavcombat3d/static'),html=fs.readFileSync(path.join(base,'index.html'),'utf8'),registry=new Map();
class Element{
 constructor(tag='div'){this.tagName=tag;this.style={};this.dataset={};this.children=[];this.value='';this.classList={add(){},remove(){},toggle(){}};this.events={}}
 set id(value){this._id=value;registry.set(value,this)}get id(){return this._id}
 append(...els){this.children.push(...els)}addEventListener(name,fn){this.events[name]=fn}reportValidity(){return true}
 getBoundingClientRect(){return {width:1050,height:960}}getContext(){return context}matches(){return false}setPointerCapture(){}
}
// Canvas calls are checked for finite coordinates; gradients use a compatible stub.
const context=new Proxy({measureText:s=>({width:s.length*7}),createRadialGradient:()=>({addColorStop(){}})}, {get:(o,k)=>o[k]||((...args)=>{for(const arg of args)if(typeof arg==='number')assert(Number.isFinite(arg),`Canvas ${k} got ${arg}`)}),set:(o,k,v)=>(o[k]=v,true)});
for(const match of html.matchAll(/id="([^"]+)"/g)){const el=new Element();el.id=match[1]}
const rates=[.5,1,2,4].map(rate=>{const el=new Element('button');el.dataset.rate=rate;return el});
const presets=['default','clear','dense'].map(preset=>{const el=new Element('button');el.dataset.preset=preset;return el});
global.document={getElementById:id=>{assert(registry.has(id),`Missing #${id}`);return registry.get(id)},createElement:tag=>new Element(tag),querySelectorAll:s=>s==='[data-rate]'?rates:s==='[data-preset]'?presets:[]};
global.window={devicePixelRatio:1,addEventListener(){}};global.location={protocol:'file:'};global.requestAnimationFrame=()=>{};global.setTimeout=()=>{};
vm.runInThisContext(fs.readFileSync(path.join(base,'params.js'),'utf8'));vm.runInThisContext(fs.readFileSync(path.join(base,'engine.js'),'utf8'));
vm.runInThisContext(html.match(/<script>([\s\S]*?)<\/script>/)[1]);
(async()=>{await Promise.resolve();assert.equal(document.getElementById('statusText').textContent,'已暂停');
for(const key of Object.keys(DEFAULT_CONFIG))assert(registry.has(key));
document.getElementById('obstacle_count').value='12';document.getElementById('obstacle_radius_min_m').value='70';document.getElementById('obstacle_radius_max_m').value='110';document.getElementById('parameterFields').events.input();
await poll();assert.equal(document.getElementById('obstacle_count').value,'12');assert.equal(document.getElementById('draftBadge').textContent,'待应用');
await document.getElementById('applyBtn').onclick();assert.equal(S.obstacles.length,12);assert.equal(S.config.obstacle_radius_min_m,70);
document.getElementById('obstacle_radius_min_m').value='500';await document.getElementById('applyBtn').onclick();assert.match(document.getElementById('formMessage').textContent,/最小半径/);assert.equal(S.config.obstacle_radius_min_m,70);
document.getElementById('discardBtn').onclick();assert.equal(document.getElementById('obstacle_radius_min_m').value,70);
await control('step');assert.equal(S.info.step,1);await control('reset');assert.equal(S.info.step,0);
for(const view of ['topView','frontView','viewBtn']){document.getElementById(view).onclick();render(100);render(200)}
console.log('UI logic smoke checks passed: every parameter, draft retention, apply/reject/discard, step/reset, camera drawing.');
})().catch(e=>{console.error(e);process.exit(1)});
