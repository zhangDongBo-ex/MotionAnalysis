// Offline unit tests of our own page script with a mock DOM; no browser or user labels.
import {readFileSync} from 'node:fs';
import {runInContext,createContext} from 'node:vm';
import {test} from 'node:test';
import assert from 'node:assert/strict';

function setup(){
  class Element {
    children:any[]=[];dataset:any={};value='';textContent='';hidden=false;disabled=false;checked=false;width=960;height=540;
    attributes:any={};handlers:any={};classList={toggle(){}};
    append(e:any){this.children.push(e);} addEventListener(k:string,v:any){this.handlers[k]=v;}
    getContext(){return new Proxy({}, {get:()=>()=>{}});} getBoundingClientRect(){return {left:0,top:0,width:960,height:600};}
    getAttribute(k:string){return this.attributes[k];} setAttribute(k:string,v:any){this.attributes[k]=v;}
    pause(){} click(){}
  }
  const elements=new Map<string,any>();const get=(id:string)=>{if(!elements.has(id))elements.set(id,new Element());return elements.get(id);};
  get('view').value='roi';
  const states=['occluded','out_of_frame','uncertain'].map(state=>{const e=new Element();e.dataset.state=state;return e;});
  const captured:any[]=[];
  const context=createContext({structuredClone,console,Blob,URL:{createObjectURL(b:any){captured.push(b);return 'mock-download';},revokeObjectURL(){}},setTimeout(){},confirm:()=>true,
    Image:class {onload:any;set src(_v:any){this.onload?.();}},localStorage:{getItem(){return null;},setItem(){}},
    document:{getElementById:get,createElement:()=>new Element(),querySelectorAll:()=>states,addEventListener(){}},
  });
  const page=readFileSync(new URL('../data/qa/joint-availability-v7-2/target-human-review-20/index.html',import.meta.url),'utf8');
  runInContext(page.match(/<script>([\s\S]*)<\/script>/)![1],context);
  return {context,get,captured,run:(s:string)=>runInContext(s,context)};
}

test('single target, group navigation, canvas mapping, next blank and invalid imports',()=>{
  const h=setup();assert.match(h.get('progress').textContent,/0 \/ 20/);
  assert.equal(h.get('jointButtons').children.filter((b:any)=>!b.hidden).length,1);
  h.get('groupSelect').value='anazo-elbow';h.get('groupSelect').onchange();
  assert.equal(h.run('current().frame_index'),153);assert.equal(h.run('joint'),'14');
  h.get('canvas').handlers.click({clientX:480,clientY:300});
  assert.equal(h.run('current().joints["14"].status'),'visible');
  assert.equal(h.run('current().joints["14"].xy[0]'),900);
  assert.equal(h.run('current().joints["14"].xy[1]'),475);
  h.get('nextBlank').onclick();assert.equal(h.run('current().frame_index'),154);assert.equal(h.run('joint'),'14');
  assert.throws(()=>h.run('let bad=structuredClone(state);bad.frames[0].target_joint="14";compatible(bad)'),/样本身份/);
});

test('complete export is gated; mock output has exactly 20 target points',async()=>{
  const h=setup();h.get('complete').onclick();assert.equal(h.captured.length,0);
  h.run('state.reviewer.name="UNIT TEST ONLY"');h.get('attest').checked=true;
  h.get('complete').onclick();assert.equal(h.captured.length,0);
  // In-memory test fixture only; never saved to the review packet or downloads.
  h.run('for(const f of state.frames) f.joints[f.target_joint]={status:"uncertain",xy:null,uncertainty_px:null}');
  h.get('complete').onclick();assert.equal(h.captured.length,1);
  const exported=JSON.parse(await h.captured[0].text());assert.equal(exported.frames.length,20);
  assert.ok(exported.frames.every((f:any)=>Object.keys(f.joints).length===1&&Object.keys(f.joints)[0]===f.target_joint));
  assert.equal(exported.status,'HUMAN_REVIEWED');assert.equal(exported.reviewer.qualification_verified,false);
});
