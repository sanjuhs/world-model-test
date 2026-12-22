"use strict";
// Only the query vector changes. No gold label or item position enters steering.
function steeringEngine(data) {
  const {models,predict} = memoryEngine(data);
  const normalize = values => {
    const length = Math.sqrt(values.reduce((s,v) => s+v*v,0));
    if (!Number.isFinite(length) || length === 0) throw Error("Invalid key");
    return values.map(v => v/length);
  };
  function steer(index, ids, target, absent, edit) {
    const key = models[index].key;
    const before = key[ids[ids.length-1]];
    const name = edit === "absent" ? absent : target;
    const source = key[name];
    const k = edit === "four" ? 4 : edit === "full" ? 48 : 8;
    const strength = edit === "one" ? 1 : edit === "half" ? .5 : 2;
    let query = before, add = Array(48).fill(0);
    let indices = [];
    if(edit === "direct") {
      ids = ids.slice();
      ids[ids.length-1] = target;
      query = source;
    } else if(edit !== "clean") {
      if(!["boost","rotate","absent","half","one","four","full"].includes(edit))
        throw Error("Unknown edit");
      const chosen = Array.from({length:48},(_,i)=>i)
        .sort((a,b)=>Math.abs(source[b])-Math.abs(source[a]) || a-b).slice(0,k);
      const move = edit === "rotate" ? 24 : 0;
      indices = chosen.map(i=>(i+move)%48);
      chosen.forEach((i,n)=>{add[indices[n]]=source[i];});
      add = normalize(add).map(v=>v*strength);
      query = normalize(before.map((v,i)=>v+add[i]));
    }
    return {...predict(index,ids,[],query), beforeQuery:before, add, query, indices};
  }
  return {models,steer};
}
