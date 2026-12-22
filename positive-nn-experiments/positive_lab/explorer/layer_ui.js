(() => {
  "use strict";
  const $=id=>document.getElementById(id);
  const pack=JSON.parse($("pack").textContent);
  const {models,predict}=layerEngine(pack);
  const [isID,areID]=pack.choices;
  const words=pack.vocab;
  const state={noun:6, suffix:3, form:0, seed:101, period:0, position:2, layer:0, unit:0, scale:1};
  let clean, shown, ids, index;
  let epoch="", runs=[], counterparts=[], group="";
  const line=(id,text)=>{$(id).textContent=text};
  const fmt=(v,k=4)=>v===0?"0":Math.abs(v)<Math.pow(.1,k)?v.toExponential(2):v.toFixed(k);
  const percent=x=>x===0?"0%":x<.00001?"<0.001%":x>.9999&&x<1?">99.99%":(x*100).toFixed(x<.01?3:2)+"%";
  const token=i=>i===2?"Start":words[i].trim()||JSON.stringify(words[i]);
  const range=(n)=>Array.from({length:n},(_,i)=>i);
  const maxIndex=x=>x.reduce((best,v,i)=>v>x[best]?i:best,0);
  const delta=z=>z[isID]-z[areID];
  const verb=z=>delta(z)>0?"is":delta(z)<0?"are":"tie";
  const signed=x=>x>0?"+"+fmt(x):x<0?"−"+fmt(-x):"0";
  function summary(logits){
    const best=maxIndex(logits);
    const total=logits.reduce((s,v)=>s+Math.exp(v),0);
    return {best,p:i=>Math.exp(logits[i])/total};
  }
  function tr(target,cells,active=false){
    const row=$(target).insertRow();
    if(active)row.className="current";
    for(const value of cells){
      const cell=row.insertCell();
      cell.textContent=String(value);
    }
    return row;
  }
  function grouped(id,labels,n){
    const groups=["In the lesson","Held out of the lesson"].map(name=>{
      const el=document.createElement("optgroup");
      el.label=name;$(id).append(el);return el;
    });
    labels.forEach((name,i)=>groups[Number(i>=n)].append(new Option(name,i)));
  }
  grouped("noun",pack.nouns.map(w=>w[0]),40);
  grouped("suffix",pack.suffixes,16);
  for(const i of range(8)){
    for(const key of ["layer","wlayer"])$(key).add(new Option(i+1,i));
    const b=document.createElement("button");
    b.textContent="L"+(i+1);
    b.setAttribute("aria-label","Layer "+(i+1));
    b.dataset.val=i;
    $("layerlist").append(b);
  }
  for(const i of range(6)){
    const b=document.createElement("button");
    b.dataset.val=i;
    $("tokens").append(b);
  }
  function switchState(key,val){
    for(const b of $(key).querySelectorAll("button"))b.setAttribute("aria-pressed",String(+b.dataset.val===val));
  }
  function onPick(container,key,reset){
    $(container).addEventListener("click",e=>{
      const v=e.target.dataset.val;
      if(v===undefined)return;
      state[key]=Number(v);
      if(key!=="scale")state.scale=1;
      paint(reset);
    });
  }
  onPick("form","form",false);
  onPick("period","period",false);
  onPick("scale","scale",false);
  onPick("tokens","position",false);
  onPick("layerlist","layer",true);
  for(const key of ["noun","suffix","seed","layer"]){
    $(key).addEventListener("change",()=>{
      state[key]=Number($(key).value);
      state.scale=1;
      paint(key==="layer");
    });
  }
  $("unit").onchange=()=>{
    const v=$("unit").valueAsNumber;
    if(Number.isInteger(v) && v>=1 && v<=128)state.unit=v-1;
    state.scale=1;
    paint(false);
  };
  $("largest").onclick=()=>paint(true);
  for(const id of ["unit","wrow","wcol"]){
    $(id).addEventListener("keydown",event=>{if(event.key==="Enter")event.target.blur()});
  }
  // The weight inspector reads the original tensors. Edits affect activations only.
  const matrices={
    down:["Feedforward output",128,64,"Unit","Output","Each unit contributes its activation times this weight to one output coordinate before normalization."],
    up:["Feedforward input",64,128,"Input","Unit","Each unit receives a weighted sum of 64 inputs. Its squared sum then competes with seven other units."],
    q:["Query",64,64,"Input","Output","Query coordinates 1–32 serve the first attention head. The rest serve the second head."],
    k:["Key",64,64,"Input","Output","Each attention head compares its query to the keys of earlier tokens."],
    v:["Value",64,64,"Input","Output","The attention weights determine how much of each earlier value to read."],
    o:["Attention output",64,64,"Input","Output","The two heads feed 64 coordinates into this matrix."],
    bias:["Distance bias",2,128,"Head","Slot","Distance zero uses slot one. These six-token prompts can use distances zero through five."],
    embedding:["Embedding",4096,64,"Word","Coordinate","Each row supplies the initial values of a token, before normalization."],
    read:["Output weights",64,4096,"Coordinate","Word","All eight exits share the same output weights. The network normalizes each column for prediction."],
    temperature:["Temperature",1,1,"Scalar","Scalar","The model scales its normalized output scores by 18 times this parameter."]
  };
  for(const [key,spec] of Object.entries(matrices))$("matrix").add(new Option(spec[0],key));
  function weight(){
    const key=$("matrix").value;
    const [name,rows,cols,rLabel,cLabel,help]=matrices[key];
    const global=["embedding","read","temperature"].includes(key);
    const l=+$("wlayer").value;
    $("wlayerlabel").hidden=global;
    $("rowlabel").hidden=$("collabel").hidden=key==="temperature";
    line("wrowname",rLabel+" (1–"+rows+")");
    line("wcolname",cLabel+" (1–"+cols+")");
    const read=(id,limit)=>{
      $(id).max=limit;
      const n=Math.min(limit,Math.max(1,Math.floor($(id).valueAsNumber||1)));
      $(id).value=n;
      return n-1;
    };
    const r=read("wrow",rows),c=read("wcol",cols);
    const model=models[index], tensor=(global?model:model.layers[l])[key];
    const value=key==="temperature"?tensor:tensor[r*cols+c];
    line("paramValue",value.toPrecision(8));
    let extra="";
    if(key==="read" || key==="embedding")extra=" · "+JSON.stringify(words[key==="read"?c:r]);
    if(key==="down" && l===state.layer && r===state.unit){
      const h=shown.layers[l].h[state.position][r];
      extra=" · Contribution at “"+token(ids[state.position])+"” = "+fmt(h*value,7);
    }
    line("paramMeta",name+" · "+rows+" × "+cols+extra);
    line("paramExplain",help);
  }
  function linkWeight(){
    $("matrix").value="down";$("wlayer").value=state.layer;
    $("wrow").value=state.unit+1;
    const down=models[index].layers[state.layer].down;
    $("wcol").value=maxIndex(down.subarray(state.unit*64,(state.unit+1)*64))+1;
    weight();
  }
  $("connect").onclick=linkWeight;
  for(const id of ["matrix","wlayer","wrow","wcol"])$(id).onchange=weight;
  function draw(){
    if(!shown)return;
    const box=$("map").getBoundingClientRect(), view=$("heat");
    const ratio=Math.max(1,window.devicePixelRatio||1);
    const w=view.width=Math.max(1,Math.round(box.width*ratio));
    const h=view.height=Math.max(1,Math.round(box.height*ratio));
    const ctx=view.getContext("2d");
    const color=id=>getComputedStyle(document.documentElement).getPropertyValue("--"+id).trim();
    const dark=color("a"), muted=color("track");
    const gap=Math.max(1,Math.round(5*ratio)), ht=(h+gap)/8;
    for(let i=0;i<8;i++){
      const y=Math.round(i*ht),bottom=Math.round((i+1)*ht)-gap;
      const acts=shown.layers[i].h[state.position];
      for(let j=0;j<128;j++){
        const x=Math.round(j*w/128);
        const space=j%8===7?Math.max(1,Math.min(Math.round(ratio*3),Math.floor(w/256))):Math.floor(w/128)>4*ratio?1:0;
        const width=Math.max(1,Math.round((j+1)*w/128)-x-space);
        ctx.fillStyle=muted;ctx.fillRect(x,y,width,bottom-y);
        ctx.globalAlpha=Math.sqrt(Math.min(1,acts[j]));
        ctx.fillStyle=dark;
        ctx.fillRect(x,y,width,bottom-y);
        ctx.globalAlpha=1;
      }
    }
    const mid=(state.unit+.5)*w/128, y=Math.round(state.layer*ht);
    const wid=Math.max(5*ratio,w/128+ratio*2);
    const left=Math.max(1,Math.min(w-wid-1,mid-wid/2));
    ctx.strokeStyle=color("b");ctx.lineWidth=2*ratio;
    ctx.strokeRect(left,y+ratio,wid,ht-gap-ratio*2);
  }
  function point(e){
    const b=$("heat").getBoundingClientRect();
    const pick=(x,n)=>Math.max(0,Math.min(n-1,Math.floor(x*n)));
    return [pick((e.clientY-b.top)/(b.height+5),8),pick((e.clientX-b.left)/b.width,128)];
  }
  function hover(i,j){
    line("where","Layer "+(i+1)+" · Unit "+(j+1)+" · "+fmt(shown.layers[i].h[state.position][j],5));
  }
  $("heat").onpointermove=e=>{if(e.pointerType==="mouse")hover(...point(e))};
  $("heat").onpointerleave=()=>hover(state.layer,state.unit);
  $("heat").onclick=e=>{
    [state.layer,state.unit]=point(e);
    state.scale=1;
    paint(false);
  };
  new ResizeObserver(draw).observe($("map"));
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change",draw);
  function compare(base){
    const {noun,suffix}=state;
    line("sensitivity","Layer "+(state.layer+1)+", unit "+(state.unit+1)+", token "+(state.position+1)+
      ". Each measurement is unedited. The verb column is the final two-way choice.");
    $("paired").replaceChildren();
    for(const f of [0,1])for(const p of [0,1]){
      const trace=(f===state.form?runs:counterparts)[p];
      const layer=trace.layers[state.layer];
      tr("paired",[pack.nouns[noun][f],p===0?"Pretrained":"After lesson",
        fmt(layer.z[state.position][state.unit],5),fmt(layer.h[state.position][state.unit],5),
        verb(trace.logits)],f===state.form&&p===state.period);
    }
    const prefix=suffix-suffix%2;
    const key=[base,noun,prefix].join("-");
    if(key!==group){
      group=key;
      $("quartet").replaceChildren();
      for(let f=0;f<2;f++)for(let d=prefix;d<prefix+2;d++){
        const prompt=pack.prompts[noun][d][f];
        const answers=[base,base+1].map(i=>verb(predict(i,prompt,null,true).logits));
        const wanted=f?"are":"is";
        const row=tr("quartet",[pack.nouns[noun][f],token(prompt[5]),wanted,...answers]);
        answers.forEach((choice,i)=>{
          row.cells[3+i].className=choice===wanted?"good":"warn";
          row.cells[3+i].textContent=choice+(choice===wanted?" ✓":" ×");
        });
      }
    }
    for(const [i,row] of Array.from($("quartet").rows).entries()){
      row.className=i===state.form*2+suffix%2?"current":"";
    }
  }
  function paint(reset){
    const {noun,suffix,form,seed,period,position,layer}=state;
    const base=models.findIndex(m=>m.seed===seed && m.period==="before");
    index=base+period;
    const key=[base,noun,suffix,form].join("-");
    if(epoch!==key){
      epoch=key;ids=pack.prompts[noun][suffix][form];
      runs=[predict(base,ids),predict(base+1,ids)];
      counterparts=[base,base+1].map(i=>predict(i,pack.prompts[noun][suffix][1-form],null,true));
    }
    clean=runs[period];
    if(reset){
      state.unit=maxIndex(clean.layers[layer].h[position]);
      state.scale=1;
    }
    const {unit,scale}=state;
    shown=scale===1?clean:predict(index,ids,{layer,unit,position,scale});
    for(const b of ["noun","suffix","seed","layer"])$(b).value=state[b];
    for(const b of ["scale","period","form"])switchState(b,state[b]);
    switchState("layerlist",layer);
    switchState("tokens",position);
    $("unit").value=unit+1;
    for(const [i,id] of ids.entries()){
      const b=$("tokens").children[i];
      b.textContent=token(id);
      b.setAttribute("aria-label","Token "+(i+1)+", "+token(id));
    }
    const nounWord=document.createElement("b");
    nounWord.textContent=pack.nouns[noun][form];
    $("sentence").replaceChildren("The ",nounWord," "+pack.suffixes[suffix]+" …");
    const seen=(noun<40?(suffix<16?"Seen in the lesson":"New location"):(suffix<16?"New subject":"New subject and location"));
    const target=form?"are":"is";
    line("context","Expected verb “"+target+"” · "+seen+" · "+(scale===1?"Unedited":scale===0?"One unit silenced":"One unit doubled"));
    const z=shown.logits;
    const top=summary(z);
    line("choice",verb(z)+(verb(z)===target?"  ✓":"  ×"));
    $("choice").className="answer "+(verb(z)===target?"good":"warn");
    line("conditional","Together “is” and “are” have "+percent(top.p(isID)+top.p(areID))+" probability");
    line("top",token(top.best));
    line("topshare",percent(top.p(top.best))+" of the full distribution");
    line("both",verb(runs[0].logits)+" → "+verb(runs[1].logits));
    line("location","Layer "+(layer+1)+" · Unit "+(unit+1)+" · “"+token(ids[position])+"”");
    line("amplitude",fmt(clean.layers[layer].h[position][unit])+" → "+fmt(shown.layers[layer].h[position][unit]));
    const margin=delta(z), shift=margin-delta(clean.logits);
    line("impact","Final “is” minus “are” score = "+signed(margin)+" nats.");
    line("scope",scale===1?"A positive score favors “is”. Try silencing the selected unit.":(
        "Change from original "+signed(shift)+" nats. "+(layer===7&&position!==5?
        "At layer eight only the last token feeds the output.":verb(clean.logits)===verb(z)?
        "The verb choice stayed the same.":"The preferred verb changed.")));
    $("exits").replaceChildren();
    for(const [i,block] of shown.layers.entries()){
      const info=summary(block.logits);
      const choice=verb(block.logits);
      const row=tr("exits",[i+1,token(info.best),percent(info.p(info.best)),percent(info.p(isID)),
                             percent(info.p(areID)),choice+(choice===target?" ✓":" ×")],i===layer);
      row.cells[2].className="extra";
      row.cells[5].className=choice===target?"good":"warn";
    }
    line("attnlabel","Layer "+(layer+1)+" at “"+token(ids[position])+"”. Each head can read earlier positions. The start token reads itself.");
    $("attn").replaceChildren();
    ids.forEach((t,i)=>tr("attn",[(i+1)+" · "+token(t),...shown.layers[layer].attention.map(h=>percent(h[position][i]))],i===position));
    compare(base);
    hover(layer,unit);
    draw();
    weight();
  }
  paint(true);
  linkWeight();
})();
