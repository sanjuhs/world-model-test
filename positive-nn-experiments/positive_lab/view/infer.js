// Float32 checkpoint data, double accumulators. No inference service.
function makeEngine(payload) {
  const d = 48, width = 24, vocab = payload.vocab
  const rows = payload.models.map(record => {
    const raw = Uint8Array.from(atob(record.data), c => c.charCodeAt(0))
    const all = new Float32Array(raw.buffer)
    let cursor = 0
    const take = n => {
      cursor += n
      return all.subarray(cursor - n, cursor)
    }
    const table = take(vocab.length*d)
    const read = take(vocab.length*d)
    const layers = [0,1].map(() => ({
      competition:record.kind==='tied_B', q:take(d*d), vo:take(d*2*d), up:take(d*5*d), bias:take(28), tau:take(240)
    }))
    if (cursor !== all.length) throw Error('Invalid matrix size')
    return { table, read, layers }
  })
  const vector = n => new Float64Array(n)
  function norm(x, rms=false) {
    let s=0
    for(const y of x) s+=y*y
    const div = Math.sqrt(s/(rms?x.length:1)+1e-6)
    return Float64Array.from(x,y=>y/div)
  }
  function mul(x,w,trans=false) {
    const k = w.length/x.length
    const dest=vector(k)
    for(let i=0;i<x.length;i++) {
      const a=x[i]
      for(let j=0;j<k;j++) dest[j]+=a*w[trans ? j*x.length+i : i*k+j]
    }
    return dest
  }
  function dot(a,b) {
    let sum=0
    for(let i=0;i<a.length;i++) sum+=a[i]*b[i]
    return sum
  }
  function block(x,w,coordinates,donor,strength) {
    const proj=x.map(v=>mul(v,w.q))
    const parts=proj.map(v=>[norm(v.slice(0,width)),norm(v.slice(width))])
    let weights,features
    const hidden=x.map((token,t)=>{
      const mix=vector(d)
      weights=[]
      for(let h=0;h<2;h++) {
        const scores=vector(x.length)
        let sum=0
        for(let i=0;i<Math.max(t,1);i++) {
          const s=12*dot(parts[t][h],parts[i][h])+4*w.bias[h*14+coordinates[t]-coordinates[i]]
          scores[i]=Math.exp(s)
          sum+=scores[i]
        }
        for(let i=0;i<scores.length;i++) scores[i]/=sum
        if(donor && t===x.length-1) {
          const a=donor[h], mass=scores[3]+scores[8]
          for(const j of [3,8]) scores[j]=(1-strength)*scores[j]+strength*mass*a[j]/(a[3]+a[8])
        }
        weights.push(scores)
        for(let i=0;i<Math.max(t,1);i++) {
          for(let j=h*width;j<(h+1)*width;j++) mix[j]+=scores[i]*x[i][j]
        }
      }
      const change=norm(mul(mul(mix,w.vo),w.vo,true),true)
      const state=norm(token.map((v,j)=>v+change[j]),true)
      features=mul(state,w.up)
      if(w.competition) {
        for(let j=0;j<features.length;j+=8) {
          let den=.5
          for(let k=j;k<j+8;k++) {
            features[k]*=features[k]
            den+=features[k]
          }
          for(let k=j;k<j+8;k++) features[k]/=den
        }
      } else {
        features=features.map((v,j)=>Math.max(0,v-w.tau[j]))
      }
      const update=norm(mul(features,w.up,true),true)
      return norm(state.map((v,j)=>v+.35*update[j]),true)
    })
    return { hidden, weights, features }
  }
  function infer(which,ids,restore=false,strength=0) {
    const {table,read,layers}=rows[which]
    const coords=ids.map((_,i)=>restore && i>=11 ? i+1 : i)
    const tokens=seq=>seq.map(k=>norm(table.subarray(k*d,(k+1)*d),true))
    const first=block(tokens(ids),layers[0],coords)
    let donor=null
    if(strength>0) {
      const swapped=ids.slice()
      swapped[0]=ids[5]; swapped[5]=ids[0]
      const prev=block(tokens(swapped),layers[0],coords).hidden
      donor=block(prev,layers[1],coords).weights
    }
    const second=block(first.hidden,layers[1],coords,donor,strength)
    return [first,second].map(({hidden,weights,features})=>{
      const query=norm(hidden[hidden.length-1])
      const logits=vocab.map((_,j)=>18*dot(query,norm(read.subarray(j*d,(j+1)*d))))
      const sum=logits.reduce((s,x)=>s+Math.exp(x),0)
      const probs=logits.map(x=>Math.exp(x)/sum)
      const top=logits.indexOf(Math.max(...logits))
      return {logits,top,probs,weights:weights.map(x=>Array.from(x)),features:Array.from(features)}
    })
  }
  return infer
}
