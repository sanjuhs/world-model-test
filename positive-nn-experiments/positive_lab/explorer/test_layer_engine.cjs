"use strict";
// Synthetic only. No checkpoints, prompts, network calls or files written.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const source = fs.readFileSync(path.join(__dirname,"layer_engine.js"),"utf8");
const layerEngine = new Function(source + "\nreturn layerEngine;")();
const ids = [2, 0, 4095, 20, 11, 64];
const width = 64, vocab = 4096, units = 128;
const buf = Buffer.alloc(788480 * 4);
let seed = 319;
function random() {
  seed = (Math.imul(1664525,seed) + 1013904223) >>> 0;
  return seed / 4294967296;
}
for (let i = 0; i < buf.length; i += 4) {
  buf.writeFloatLE(random() < .8 ? .00001 : random(),i);
}
const record = {seed:101,period:"before",temperature:0.8,weights:buf.toString("base64")};
const engine = layerEngine({models:[record,{...record,period:"after",temperature:1.6}]});
const model = engine.models[0];
let offset = 0;
function verify(w,n) {
  assert.equal(w.length,n);
  assert.equal(w[0],buf.readFloatLE(offset));
  offset += n*4;
  assert.equal(w[n-1],buf.readFloatLE(offset-4));
}
verify(model.embedding,vocab*width);
verify(model.read,width*vocab);
for (const l of model.layers) {
  for (const m of [l.q,l.k,l.v,l.o]) verify(m,width*width);
  verify(l.up,width*units);
  verify(l.down,units*width);
  verify(l.bias,256);
}
assert.equal(offset,buf.length);

// Separate scalar implementation in double precision with one row per call.
function matrix(x, w) {
  const cols = w.length / x.length;
  const y = Array(cols).fill(0);
  for (let j = 0; j < cols; ++j) {
    for (let i = 0; i < x.length; ++i) y[j] += x[i] * w[i*cols+j];
  }
  return y;
}
const dot = (x,y) => x.reduce((s,a,i) => s + a*y[i],0);
function normalize(x, rms=false) {
  const d = Math.sqrt(1e-6 + dot(x,x)/(rms ? x.length : 1));
  return x.map(a => a/d);
}
function residual(x,y,scale) {
  const b = normalize(y,true);
  return normalize(x.map((a,j) => a + scale*b[j]),true);
}
function close(got,want) {
  assert.equal(got.length,want.length);
  for (let i = 0; i < want.length; ++i) {
    assert.ok(Math.abs(got[i]-want[i]) < 3e-5, "Mismatch at "+i+": "+got[i]+" versus "+want[i]);
  }
}
function compare(edit) {
  const trace = engine.predict(0,ids,edit);
  let rows = ids.map(id => normalize(Array.from(model.embedding.slice(id*64,(id+1)*64)),true));
  for (let depth = 0; depth < 8; ++depth) {
    const layer = model.layers[depth], actual = trace.layers[depth];
    const values = rows.map(x => matrix(x,layer.v));
    rows = rows.map((x,i) => {
      const mixed = [];
      for (const head of [0,1]) {
        const part = x => x.slice(head*32,head*32+32);
        const q = normalize(part(matrix(x,layer.q)));
        const a = rows.map((prev,j) => {
          if (j >= i && !(i === 0 && j === 0)) return 0;
          const k = normalize(part(matrix(prev,layer.k)));
          return Math.exp(12*dot(q,k) + 4*layer.bias[head*128+i-j]);
        });
        const sum = a.reduce((s,t) => s+t,0);
        const att = a.map(t => t/sum);
        close(actual.attention[head][i],att);
        for (let r = 0; r < 32; ++r) mixed.push(dot(att,values.map(y => y[head*32+r])));
      }
      const u = residual(x,matrix(mixed,layer.o),1);
      const z = matrix(u,layer.up);
      const h = z.map((value,j) => {
        const start = Math.floor(j/8)*8;
        const group = z.slice(start,start+8);
        const factor = edit && depth === edit.layer && i === edit.position && j === edit.unit ? edit.scale : 1;
        return factor*value*value/(0.5+dot(group,group));
      });
      const state = residual(u,matrix(h,layer.down),.35);
      close(actual.z[i],z);
      close(actual.h[i],h);
      close(actual.state[i],state);
      return state;
    });
    const row = normalize(rows[5]);
    const logits = Array.from({length:4096}, (_,j) => {
      const col = row.map((_,k) => model.read[k*4096+j]);
      return 18*model.temperature*dot(row,normalize(col));
    });
    close(actual.logits,logits);
  }
  assert.equal(trace.logits,trace.layers[7].logits);
  return trace;
}

const clean = compare(null);
const edit = {layer:2,position:2,unit:17,scale:0};
const changed = compare(edit);
assert.ok(clean.layers[2].h[2][17] > 0);
assert.equal(changed.layers[2].h[2][17],0);
assert.deepEqual(changed.layers[2].z,clean.layers[2].z);
assert.notDeepEqual(changed.logits,clean.logits);
assert.deepEqual(engine.predict(0,ids,{...edit,scale:1}),clean);
const fast = engine.predict(0,ids,edit,true);
assert.equal(fast.layers[0].logits,null);
assert.deepEqual(fast.logits,changed.logits);
assert.deepEqual(engine.predict(0,ids,{...edit,layer:7,scale:2}).logits,clean.logits);
assert.notDeepEqual(engine.predict(0,ids,{...edit,layer:7,position:5,scale:2}).logits,clean.logits);
close(engine.predict(1,ids,null,true).logits,clean.logits.map(a => a*2));
assert.throws(() => engine.predict(0,ids,{...edit,scale:-1}));
assert.throws(() => engine.predict(0,ids,{...edit,position:6}));
assert.throws(() => engine.predict(0,[...ids.slice(1),4096]));
assert.throws(() => engine.predict(0,ids.slice(1)));
assert.throws(() => layerEngine({models:[{...record,weights:"AA=="}]}));
console.log("Synthetic B decoder, attention, all exits and unit edits passed.");
