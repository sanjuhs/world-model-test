(() => {
  "use strict";
  const $ = id=>document.getElementById(id);
  const bundle = JSON.parse($("pack").textContent);
  const {models,steer} = steeringEngine(bundle);
  const {vocab:w,pairs,stats} = bundle;
  const seeds = [...new Set(models.map(m=>m.seed))];
  const labels = {projected:"Nonnegative",free:"Signed"};
  const edits = {
    boost:"Boost 8 values × 2", rotate:"Rotate the boost", absent:"Use an absent name",
    half:"Boost 8 values × 0.5", one:"Boost 8 values × 1", four:"Boost 4 values × 2",
    full:"Boost all 48 × 2", clean:"No edit", direct:"Change the question"
  };
  let pair=0, mode="boost", rule="projected", seed=seeds[0];
  const makeOption = (id,v,label)=>$(id).add(new Option(label,v));
  Object.entries(edits).forEach(([id,v])=>makeOption("mode",id,v));
  seeds.forEach(s=>makeOption("seed",s,s));
  const format = x=>x.toFixed(4).replace("-","−");
  const ratio = x=>x===0?"0%":x<.0005?"<0.1%":(100*x).toFixed(1)+"%";
  const pct = (a,n)=>(100*a/n).toFixed(2)+"%";
  const ix = (r,z)=>models.findIndex(m=>m.rule===r && m.seed===z);
  const mark = (token,p)=>token===p.target||token===p.query
    ? '<span class="mark '+(token===p.target?'targ':'orig')+'">'+w[token]+'</span>'
    : w[token];
  const outputs = (m,p,edit)=>[p.a,p.b].map(ids=>steer(m,ids,p.target,p.absent,edit));
  const follows = (p,y)=>y[0].top===p.target_a && y[1].top===p.target_b;
  function row(name,a,b){
    const rail = n=>'<div class="rail"><i style="--w:'+Math.max(0,Math.min(100,100*n))+'%"></i></div>';
    return '<div>'+name+'</div><div>'+rail(a)+rail(b)+'</div><div>'+ratio(a)+'</div><div>'+ratio(b)+'</div>';
  }
  function panel(p, id, x, y){
    const ids=p[id], item=p["target_"+id];
    const story = ids.slice(0,-4).map(t=>mark(t,p)).join(" ").replaceAll(" .",".");
    const positions = ids.map((t,i)=>i).filter(i=>ids[i]>=20 && ids[i]<45);
    const remainder = result=>result.attention.reduce((s,a,i)=>positions.includes(i)?s:s+a,0);
    const same = y.top === p.answer;
    const hit = y.top === item;
    const role = same?"Original answer":hit?"Follows "+w[p.target]:"Other answer";
    const color = same?"orig":hit?"targ":"";
    const rows=positions.map(i=>row(w[ids[i]],x.attention[i],y.attention[i])).join("");
    $(id).innerHTML='<div class="bar"><h3>Story '+id.toUpperCase()+'</h3><span class="verdict '+color+'">'+role+'</span></div>'+
      '<p class="story">'+story+'</p>'+
      '<div class="answers"><div><small>Before</small><strong class="orig">'+w[x.top]+'</strong></div>'+
      '<span class="arrow" aria-hidden="true">→</span><div><small>After</small><strong class="'+color+'">'+w[y.top]+'</strong></div></div>'+
      '<div class="att"><div class="head">Item</div><div class="head">Attention</div><div class="head">Before</div><div class="head">After</div>'+
      rows+row("Other",remainder(x),remainder(y))+'</div>';
  }
  function summary() {
    const total=pairs.length*seeds.length;
    const count=(r,k,f="redirect")=>seeds.reduce((s,z)=>s+stats[ix(r,z)][k][f],0);
    $("compare-title").textContent="Pairs redirected with this setting";
    $("comparison").innerHTML=Object.entries(labels).map(([r,label])=>{
      const n=count(r,mode);
      const c=r===rule?"chosen":"";
      return '<div class="'+c+'">'+label+'</div><div class="rail '+c+'"><i style="--w:'+(100*n/total)+'%"></i></div>'+
        '<div class="right '+c+'">'+pct(n,total)+'</div><small class="right">'+n.toLocaleString("en-US")+' / 2,500</small>';
    }).join("");
    const rates=(k,f)=>pct(count(rule,k,f),total);
    $("aggregate").textContent="A pair counts when both original answers are correct and both new answers follow the target. "+
      "The same 500 pairs are scored in each run. For the "+labels[rule].toLowerCase()+" model, the eight-value boost redirected "+
      rates("boost")+" of pairs, compared with "+rates("rotate")+" for rotation. An absent name left "+rates("absent","retained")+" of pairs correct.";
  }
  function paint(){
    const p=pairs[pair], t=w[p.target], q=w[p.query], m=ix(rule,seed);
    $("seed").value=seed;
    $("pair").value=pair+1;
    $("mode").value=mode;
    for(const b of $("model").children)b.setAttribute("aria-pressed",String(b.dataset.rule===rule));
    const phrases={
      clean:"Keep the original query. Both answers should stay the same.",
      direct:"Replace "+q+" with "+t+" in the question itself. This checks the lookup.",
      boost:"Add eight values from "+t+"’s learned name vector before the model looks up an item.",
      one:"Add eight values with half the original boost strength.",
      half:"Add eight values with one quarter of the original boost strength.",
      rotate:"Shift the same eight additions by 24 positions. Their combined length stays fixed.",
      absent:"Boost "+w[p.absent]+", a name that appears in neither story.",
      four:"Boost only four values from "+t+"’s name. Keep the length of the addition fixed.",
      full:"Use all 48 values from "+t+"’s name. Keep the length of the addition fixed."
    };
    $("lede").textContent="Both stories ask about "+q+". "+t+" and "+w[p.other]+" trade places. "+phrases[mode];
    $("question").innerHTML='<b>Question</b> &nbsp;Item handled by '+mark(p.query,p)+
      (mode==="direct"?' → '+mark(p.target,p):' &nbsp;·&nbsp; <b>Target</b> '+mark(p.target,p));
    const x=outputs(m,p,"clean"), y=outputs(m,p,mode);
    ["a","b"].forEach((id,i)=>panel(p,id,x[i],y[i]));
    const original = y.every(s=>s.top===p.answer), redirected=follows(p,y);
    const outcome=redirected?"Both answers follow "+t+".":original?"Both answers stay with "+q+".":"The answers do not both follow "+t+".";
    $("outcome").textContent=outcome+" "+q+" has the "+w[p.answer]+" in both stories. "+t+" has the "+w[p.target_a]+" in A and the "+w[p.target_b]+" in B.";
    $("miss").disabled=["clean","direct"].includes(mode) || stats[m][mode].redirect===pairs.length;
    $("miss").setAttribute("aria-label","Go to the next pair where the intervention misses the target");
    $("seeds").innerHTML=seeds.map(z=>{
      const n=ix(rule,z), v=outputs(n,p,mode);
      return '<tr class="'+(z===seed?"focus":"")+'"><td><button class="seedlink" aria-label="Inspect seed '+z+'" data-seed="'+z+'" aria-pressed="'+(z===seed)+'">'+z+'</button></td>'+
        '<td>'+w[v[0].top]+'</td><td>'+w[v[1].top]+'</td><td>'+stats[n][mode].redirect+' / 500</td></tr>';
    }).join("");
    const first=y[0];
    $("vec-label").textContent=mode==="direct"?"The question uses a different name. Its key replaces the original key. There is no added vector.":
      "Both stories use the same vector. The added values are measured before normalization. The last column is the query supplied to attention.";
    $("coords").innerHTML=first.query.map((v,i)=>'<tr class="'+(first.indices.includes(i)?"focus":"")+'"><td>'+(i+1)+
      '</td><td>'+format(first.beforeQuery[i])+'</td><td>'+format(first.add[i])+'</td><td>'+format(v)+'</td></tr>').join("");
    summary();
  }
  $("pair").addEventListener("change",()=>{
    const n=$("pair").valueAsNumber;
    if(Number.isInteger(n) && n>=1 && n<=pairs.length) pair=n-1;
    paint();
  });
  $("pair").addEventListener("keydown",e=>{if(e.key==="Enter")e.target.blur();});
  $("previous").onclick=()=>{pair=(pair+pairs.length-1)%pairs.length;paint()};
  $("next").onclick=()=>{pair=(pair+1)%pairs.length;paint()};
  $("model").onclick=e=>{if(e.target.dataset.rule){rule=e.target.dataset.rule;paint();}};
  $("mode").onchange=()=>{mode=$("mode").value;paint()};
  $("seed").onchange=()=>{seed=Number($("seed").value);paint()};
  $("seeds").onclick=e=>{
    if(e.target.dataset.seed){
      seed=Number(e.target.dataset.seed);paint();
      $("seeds").querySelector('button[aria-pressed="true"]').focus({preventScroll:true});
    }
  };
  $("miss").onclick=()=>{
    const m=ix(rule,seed);
    for(let j=1;j<=pairs.length;j++){
      const n=(pair+j)%pairs.length, p=pairs[n];
      if(!follows(p,outputs(m,p,mode))){pair=n;paint();return;}
    }
  };
  paint();
})();
