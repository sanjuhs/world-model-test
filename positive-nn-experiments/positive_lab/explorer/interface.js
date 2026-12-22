(() => {
  const $ = id => document.getElementById(id);
  const data = JSON.parse($("pack").textContent);
  const {models,predict} = memoryEngine(data);
  const words = data.vocab;
  const rules = ["projected","free"];
  const labels = {projected:"Nonnegative",free:"Signed"};
  const seedIds = [...new Set(models.map(m => m.seed))];
  let target = data.nouns.indexOf(words.indexOf("cherry"));
  let seed = seedIds[0], ask = 0, swapped = false, count = 8, edit = "selected";
  const addOptions = (el,items) => items.forEach(([value,name]) => el.add(new Option(name,value)));
  const percent = x => (100*x).toFixed(1)+"%";
  const decimal = n => n.toFixed(4).replace("-","−");
  const row = (items,cls="") => '<tr class="'+cls+'">'+items.map(x=>'<td>'+x+'</td>').join("")+"</tr>";
  const pressed = (el,value) => el.setAttribute("aria-pressed",String(value));
  const setGroup = (id,value) => [...$(id).children].forEach(b=>pressed(b,String(value)===b.dataset.val));
  const indexFor = (r,z) => models.findIndex(m=>m.rule===r && m.seed===z);
  function buttons(id,callback){
    $(id).addEventListener("click",e=>{
      const btn=e.target.closest("button[data-val]");
      if(!btn) return;
      callback(btn.dataset.val);
      paint();
    });
  }
  function sceneChanged(){
    ask=0;
    swapped=false;
    const current = data.scenes[target];
    $("word").value=current.noun;
    $("ask").innerHTML=current.owners.map((p,j)=>'<button data-val="'+j+'">'+words[current.ids[p]]+'</button>').join("");
    paint();
  }
  function bars(r,v,removed,max){
    const pat="removed-"+r;
    let marks='<defs><pattern id="'+pat+'" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(35)"><rect width="4" height="4" fill="var(--hot-pale)"/><rect width="2" height="4" fill="var(--hot)"/></pattern></defs>';
    for(let i=0;i<48;i++){
      const x=10*i+1;
      const active=removed.includes(i);
      const height=Math.abs(v[i])*45/max;
      const ink=active?"url(#"+pat+")":v[i]>=0?"var(--accent)":"var(--cool)";
      const y=v[i]>=0?50-height:50;
      if (active) marks+='<rect x="'+x+'" y="1" width="8" height="98" rx="1" fill="var(--hot-pale)"/>';
      marks+='<rect x="'+x+'" y="'+y+'" width="8" height="'+height+'" fill="'+ink+'" rx="1"/>';
      if (active) marks+='<rect x="'+x+'" y="96" width="8" height="3" fill="var(--hot)"/>';
    }
    const desc='48 retrieved values. '+(removed.length?'Silenced coordinates '+removed.map(i=>i+1).join(", ")+'.':'No values silenced.');
    return '<svg viewBox="0 0 480 100" preserveAspectRatio="none" role="img" aria-label="'+desc+'">'+
      '<path d="M0 5H480M0 95H480" stroke="var(--grid)" stroke-dasharray="2 4"/>'+marks+
      '<path d="M0 50H480" stroke="var(--line)" stroke-width=".9"/></svg>'+
      '<div class="axis"><span>01</span><span>12</span><span>24</span><span>36</span><span>48</span></div>';
  }
  function trace(r,out,expected,max){
    const after=words[out.top],before=words[out.before],changed=out.top!==out.before;
    const note=out.top===expected?"Correct":changed?"Answer changed":"Incorrect";
    return '<div class="trace" data-model="'+r+'"><div class="left"><h3>'+labels[r]+'</h3>'+
      '<div class="pred"><span>'+before+'</span><em>→</em><b class="'+(changed?'changed':'')+'">'+after+'</b></div>'+
      '<span class="result">'+note+'</span></div>'+
      '<div class="plot">'+bars(r,out.read,out.remove,max)+'</div>'+
      '<div class="signal"><div class="amount">'+percent(out.share)+'</div><small>of squared signal removed</small></div></div>';
  }
  let active;
  function weights(){
    const r=$("inspect").value;
    const o=active[r];
    const model=models[indexFor(r,seed)];
    const token=Number($("word").value);
    $("wordweights").innerHTML='Context strength <strong>'+decimal(model.strength[token])+'</strong> &nbsp;·&nbsp; Attention priority <strong>'+decimal(model.priority[token])+'</strong>';
    $("values").innerHTML=o.read.map((x,j)=>row([String(j+1).padStart(2,"0"),decimal(x),decimal(o.edited[j]),decimal(model.key[token][j]),decimal(model.value[token][j]),decimal(model.read[token][j])],o.remove.includes(j)?"hit":"")).join("");
  }
  function changeSeed(z){
    seed=z;
    $("seed").value=String(z);
    paint();
  }
  function paint(){
    const scene=data.scenes[target],name=scene.ids[scene.owners[ask]];
    const ids=(swapped?scene.swap:scene.ids).slice();
    ids[scene.query]=name;
    const last=scene.objects.at(-1)+1;
    const slot=scene.owners.findIndex(pos=>ids[pos]===name);
    const expected=ids[scene.objects[slot]];
    pressed($("swap"),swapped);
    $("swap").textContent=swapped?"⇄  Restore original names":"⇄  Swap the first two names";
    setGroup("size",count);
    setGroup("edit",edit);
    setGroup("ask",ask);
    for(const btn of $("edit").children) btn.disabled=count===0;
    $("story").innerHTML=ids.slice(0,last+1).map((id,i)=>{
      const word=words[id];
      if (word===".") return ".";
      const decorated=id===scene.noun?'<mark>'+word+'</mark>':id===name?'<b>'+word+'</b>':word;
      return (i?" ":"")+decorated;
    }).join("");
    $("expected").innerHTML='Expected <strong>'+words[expected]+'</strong>';
    const outs={};
    for (const z of seedIds) {
      outs[z]={};
      for (const r of rules){
        const index=indexFor(r,z);
        const remove=count?models[index].masks[target][count][edit]:[];
        outs[z][r]={...predict(index,ids,remove),remove};
      }
    }
    active=outs[seed];
    const max=Math.ceil(10*Math.max(...rules.flatMap(r=>active[r].read.map(Math.abs))))/10||1;
    $("compare").innerHTML=rules.map(r=>trace(r,active[r],expected,max)).join("");
    $("notes").textContent="Bars show 48 values before editing, on a shared scale from −"+max.toFixed(1)+" to +"+max.toFixed(1)+". "+
      (count?"Hatching marks the "+count+" values set to zero in each model. The chosen coordinates differ by model.":"No features are silenced.");
    $("seedlist").innerHTML='<span class="stub"></span>'+seedIds.map(z=>'<button data-seed="'+z+'" aria-label="Inspect training seed '+z+'" aria-pressed="'+(z===seed)+'">'+z+'</button>').join("")+
      rules.map(r=>'<small>'+labels[r]+'</small>'+seedIds.map(z=>{
        const o=outs[z][r];
        return '<span class="entry '+(o.top!==o.before?'changed':'')+'">'+words[o.top]+'</span>';
      }).join("")).join("");
    $("aggregate").textContent="Underlining marks a changed answer. Across the full study, 9 of 25 nouns met the eight-feature criterion in the nonnegative model and none in the signed model. "+
      "For "+words[scene.noun]+", the nonnegative model "+(data.qualified.includes(words[scene.noun])?"met":"did not meet")+" that criterion.";
    $("attention").innerHTML=ids.slice(0,-1).map((token,i)=>row([words[token],...rules.map(r=>{
      const val=active[r].attention[i];
      return val<.00005?"&lt;0.005%":(100*val).toFixed(3)+"%";
    })])).join("");
    $("hashes").innerHTML='Checkpoint SHA-256 for seed '+seed+'<br>'+rules.map(r=>labels[r]+'<br><code>'+models[indexFor(r,seed)].sha256+'</code>').join('<br>');
    weights();
  }
  addOptions($("noun"),data.nouns.map((id,i)=>[i,words[id]]).sort((a,b)=>a[1].localeCompare(b[1])));
  addOptions($("seed"),seedIds.map(z=>[z,z]));
  addOptions($("word"),words.map((name,i)=>[i,name]));
  $("noun").value=String(target);
  $("noun").onchange=()=>{target=Number($("noun").value);sceneChanged();};
  $("seed").onchange=()=>changeSeed(Number($("seed").value));
  $("swap").onclick=()=>{swapped=!swapped;paint();};
  $("word").onchange=weights;
  $("inspect").onchange=weights;
  $("seedlist").onclick=e=>{
    const b=e.target.closest("button[data-seed]");
    if(b){changeSeed(Number(b.dataset.seed));$("seedlist").querySelector('[aria-pressed="true"]').focus({preventScroll:true});}
  };
  buttons("size",v=>{count=Number(v);});
  buttons("edit",v=>{edit=v;});
  buttons("ask",v=>{ask=Number(v);});
  sceneChanged();
})();
