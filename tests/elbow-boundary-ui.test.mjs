// Logic checks with a minimal DOM, not a claim of browser layout testing.
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import test from 'node:test';

function setup() {
  const frames=Array.from({length:13},(_,i)=>({index:i,source_t:17+i/30,image:`raw-${i}.png`,image_sha256:`sha${i}`,width:1080,height:1920,status:'unreviewed',xy:null}));
  const packet={schema:'test',packet_id:'test-13',joint_id:14,joint_name:'elbow',source_url:'test',source_sha256:'clip',selection_manifest_sha256:'manifest',frames};
  const elements=new Map(), exports=[];
  const element=id=>{if(!elements.has(id))elements.set(id,{value:'',checked:false,handlers:{},addEventListener(t,f){this.handlers[t]=f},getContext(){return {clearRect(){},drawImage(){},beginPath(){},arc(){},stroke(){}}},getBoundingClientRect(){return {left:0,top:0,width:325,height:350}}});return elements.get(id)};
  const buttons=['occluded','uncertain','unreviewed'].map(s=>Object.assign(element(s),{dataset:{state:s}}));
  const context=vm.createContext({structuredClone,console,Blob,setTimeout:f=>f(),confirm:()=>true,
    document:{getElementById:element,querySelectorAll:()=>buttons,createElement:()=>({click(){}})},
    window:{addEventListener(){}},URL:{createObjectURL(blob){exports.push(blob);return 'blob:test'},revokeObjectURL(){}},
    Image:class{set src(v){this.onload()}}});
  const html=readFileSync(new URL('../scripts/elbow_boundary_review.html',import.meta.url),'utf8');
  const js=html.match(/<script>([\s\S]*)<\/script>/)[1].replace('__PACKET_DATA__',JSON.stringify(packet));
  vm.runInContext(js,context);
  return {elements,context,exports,packet,run:s=>vm.runInContext(s,context)};
}

test('scaled crop click maps to original pixels; all 13 frames navigable; incomplete export blocked',()=>{
  const h=setup();h.elements.get('canvas').handlers.click({clientX:150,clientY:150});
  assert.equal(h.run('JSON.stringify(state.frames[0].xy)'), '[550,950]');
  h.elements.get('export').onclick();assert.equal(h.exports.length,0);
  for(let i=0;i<20;i++)h.elements.get('next').onclick();
  assert.equal(h.run('index'),12);assert.equal(h.elements.get('next').disabled,true);
});

test('draft round-trip restores only labels, requires renewed attestation, rejects foreign packet',async()=>{
  const h=setup();h.elements.get('canvas').handlers.click({clientX:150,clientY:150});
  h.elements.get('name').value='Synthetic test';h.elements.get('draft').onclick();
  const draft=JSON.parse(await h.exports[0].text());assert.equal(draft.human_attestation,false);
  const event=data=>({target:{files:[{text:async()=>JSON.stringify(data)}],value:'file'}});
  await h.elements.get('import').onchange(event(draft));
  assert.equal(h.run('JSON.stringify(state.frames[0].xy)'), '[550,950]');
  assert.equal(h.run('index'),1);assert.equal(h.elements.get('attest').checked,false);
  draft.packet_id='foreign';await h.elements.get('import').onchange(event(draft));
  assert.match(h.elements.get('message').textContent,/导入失败/);
  assert.equal(h.run('state.packet_id'),h.packet.packet_id);
});

test('unknown frames export with null coordinates; explicit attestation required',async()=>{
  const h=setup();
  for(let i=0;i<13;i++){h.elements.get('uncertain').onclick();h.elements.get('next').onclick()}
  h.elements.get('name').value='Synthetic test';h.elements.get('export').onclick();
  assert.equal(h.exports.length,0);
  h.elements.get('attest').checked=true;h.elements.get('export').onclick();
  const result=JSON.parse(await h.exports[0].text());
  assert.equal(result.frames.length,13);assert.equal(result.human_attestation,true);
  assert.ok(result.frames.every(f=>f.status==='uncertain'&&f.xy===null));
  assert.equal(result.reviewer.qualification_verified,false);
});
