"use strict";
// Pure inference for the 48-dimensional sentence memory in positive_lab/scope.py.
// predict() only reads token IDs, weights and optional explicit edits.
function memoryEngine(bundle) {
  const D = 48;
  const N = bundle.vocab.length;
  const period = bundle.vocab.indexOf(".");
  const unpack = str => {
    const bytes = Uint8Array.from(atob(str), char => char.charCodeAt(0));
    const raw = new DataView(bytes.buffer);
    if (bytes.length !== D * N * 4) throw Error("Unexpected weight dimensions");
    return Array.from({length:N}, (_,i) => Array.from({length:D}, (_,j) =>
      raw.getFloat32(4 * (i*D+j), true)));
  };
  const models = bundle.models.map(m => ({...m,
    key:unpack(m.key), value:unpack(m.value), read:unpack(m.read)}));
  const zeros = () => Array(D).fill(0);
  function dot(a,b) {
    let s = 0;
    for (let i=0; i<D; i++) s += a[i] * b[i];
    return s;
  }
  function norm(v) {
    return Math.sqrt(dot(v,v) + 1e-6);
  }
  function project(model, v) {
    const div = norm(v);
    return model.read.map(w => 18 * dot(w,v)/div);
  }
  function predict(index, ids, remove=[], queryOverride=null) {
    const model = models[index];
    const query = queryOverride ?? model.key[ids[ids.length-1]];
    const sum = zeros();
    const affinity = ids.map((token,i) => {
      if (token === period) sum.fill(0);
      const similarity = dot(sum, query)/norm(sum);
      if (token !== period) {
        for(let j=0; j<D; j++) sum[j] += model.key[token][j] * model.strength[token];
      }
      return similarity;
    });
    const scores = ids.map((token,i) => i === ids.length-1 ? 0 :
       Math.exp(12*affinity[i] + 4*model.priority[token]));
    const mass = scores.reduce((a,b) => a+b,0);
    const attention = scores.map(x => x/mass);
    const read = zeros();
    ids.forEach((token,i) => {
      for(let j=0; j<D; j++) read[j] += model.value[token][j]*attention[i];
    });
    const edited = read.slice();
    for (const j of remove) edited[j] = 0;
    const energy = dot(read,read);
    const share = energy ? remove.reduce((a,j) => a+read[j]*read[j],0)/energy : 0;
    const clean = project(model,read);
    const logits = project(model,edited);
    const top = xs => xs.indexOf(Math.max(...xs));
    return {affinity,attention,read,edited,share,clean,logits,top:top(logits),before:top(clean)};
  }
  return {models,predict};
}
