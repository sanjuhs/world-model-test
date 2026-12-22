// This file runs only during offline verification. No reference data enter the viewer.
const [pack, expected, traces] = JSON.parse(require("node:fs").readFileSync(0,"utf8"));
const {models,predict}=layerEngine(pack);
const result={examples:0,choices_wrong:0, verb_rank_differences:0,
              logit_error:0,normalizer_error:0,trace_cases:0,edited_traces:0,
              max_trace_error:{h:0,state:0,z:0,attention:0,logits:0}};
function compare(key,x,y){
  if(typeof y==='number'){
    if (!Number.isFinite(x)||x<0) throw Error("Invalid "+key);
    result.max_trace_error[key]=Math.max(result.max_trace_error[key],Math.abs(y-x));
    return;
  }
  if(x.length!==y.length) throw Error(key+" shape");
  for(let i=0;i<y.length;i++) compare(key,x[i],y[i]);
}
for(const row of traces){
  const out=predict(row.model,row.ids,row.edit);
  if(out.layers.length!==8 || row.layers.length!==8) throw Error("depth");
  for(const [i,layer] of row.layers.entries()){
    for(const k in result.max_trace_error) compare(k,out.layers[i][k],layer[k]);
  }
  compare("logits",out.logits,row.layers[7].logits);
  if(row.edit) result.edited_traces++;
  result.trace_cases++;
}
for(let m=0;m<models.length;m++){
 for(let i=0;i<64;i++)for(let j=0;j<26;j++)for(let k=0;k<2;k++){
   const ids=pack.prompts[i][j][k];
   const [s,p,logsum,rs,rp]=expected[m][i][j][k];
   const z=predict(m,ids,null,true).logits;
   if(z.length!==4096)throw Error("Vocab");
   const a=z[pack.choices[0]], b=z[pack.choices[1]];
   let sum=0,ar=1,br=1;
   for(let v=0;v<z.length;v++){
     if(z[v]<0 || !Number.isFinite(z[v])) throw Error("Invalid logit");
     sum+=Math.exp(z[v]);
     if(z[v]>a)ar++;
     if(z[v]>b)br++;
   }
   result.examples++;
   if(Math.sign(a-b)!==Math.sign(s-p))result.choices_wrong++;
   if(ar!==rs)result.verb_rank_differences++;
   if(br!==rp)result.verb_rank_differences++;
   result.logit_error=Math.max(result.logit_error,Math.abs(s-a),Math.abs(p-b));
   result.normalizer_error=Math.max(result.normalizer_error,Math.abs(logsum-Math.log(sum)));
 }
 console.error("Validated model",m+1,"of",models.length);
}
console.log(JSON.stringify(result));
