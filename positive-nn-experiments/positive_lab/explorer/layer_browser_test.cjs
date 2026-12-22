/* Offline smoke test. Requires an installed Playwright and its Chromium. */
const assert=require("node:assert/strict");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const {chromium}=require(process.env.PLAYWRIGHT_CORE || "playwright-core");
const file=pathToFileURL(path.resolve(__dirname,"../../LAYER_EXPLORER.html")).href;
(async()=>{
 const browser=await chromium.launch({headless:true});
 try {
 const context=await browser.newContext({offline:true});
 const page=await context.newPage();
 const errors=[];
 page.on("pageerror",e=>errors.push(e.message));
 page.on("request",r=>{if(!r.url().startsWith("file:"))errors.push("unexpected request "+r.url());});
 page.setDefaultTimeout(4000);
 await page.setViewportSize({width:1250,height:950});
 await page.goto(file);
 const loc = s => page.locator(s);
 const checkStart=async()=>{
   assert.deepEqual(errors,[]);
   assert.equal(await loc("#noun option").count(),64);
   assert.equal(await loc("#suffix option").count(),26);
   assert.equal(await loc("#tokens button").count(),6);
   assert.equal(await loc("#exits tr").count(),8);
   assert.equal(await loc("#quartet tr").count(),4);
   assert.equal(await loc("#attn tr").count(),6);
   assert.equal(await loc("#sentence").innerText(),"The bird by the trees …");
   assert.equal(await loc("#both").innerText(),"are → is");
   assert.ok((await loc("#choice").innerText()).startsWith("are"));
   assert.ok(await loc("#heat").evaluate(c=>{
     const a=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
     return c.width>200 && c.height>180 && new Set(a).size>30;
   }));
 };
 await checkStart();
 if(process.env.PREVIEW)await page.screenshot({path:path.join(process.env.PREVIEW,"desktop.png"),fullPage:true});
 const initial=await loc("#impact").innerText();
 console.log("Initial",initial,await loc("#where").innerText(),await loc("#top").innerText());
 await loc("#scale button").first().click();
 assert.notEqual(await loc("#impact").innerText(),initial);
 assert.match(await loc("#amplitude").textContent(),/→ 0$/);
 console.log("Silenced",await loc("#impact").innerText(),await loc("#choice").innerText());
 await loc("#scale button").last().click();
 assert.notEqual(await loc("#impact").innerText(),initial);
 console.log("Doubled",await loc("#impact").innerText(),await loc("#choice").innerText());
 const selectedUnit=await loc("#unit").inputValue();
 await loc("#period button").last().click();
 assert.equal(await loc("#unit").inputValue(),selectedUnit);
 assert.equal(await loc("#paired tr").count(),4);
 assert.match(await loc("#choice").innerText(),/^is/);
 assert.equal(await loc("#top").innerText(),"is");
 await loc("#form button").last().click();
 assert.equal(await loc("#sentence").innerText(),"The birds by the trees …");
 assert.match(await loc("#choice").innerText(),/^are/);
 await loc("#noun").selectOption("45");
 await loc("#suffix").selectOption("21");
 assert.equal(await loc("#sentence").innerText(),"The cats beside the boats …");
 for(const [seed,want] of [["101","are"],["202","are"],["303","is"]]){
   await loc("#seed").selectOption(seed);
   assert.ok((await loc("#choice").innerText()).startsWith(want));
 }
 await loc("#layerlist button").last().click();
 await loc("#scale button").first().click();
 assert.match(await loc("#scope").innerText(),/Change from original 0 nats/);
 await loc("#tokens button").last().click();
 await loc("#largest").click();
 await loc("#scale button").first().click();
 assert.doesNotMatch(await loc("#scope").innerText(),/Change from original 0 nats/);
 const rect=await loc("#heat").boundingBox();
 await loc("#heat").click({position:{x:rect.width*.23,y:rect.height*.4}});
 assert.equal(await loc("#layer").inputValue(),"3");
 assert.equal(await loc("#unit").inputValue(),"30");
 await loc("#unit").fill("128");await loc("#unit").press("Enter");
 assert.match(await loc("#location").innerText(),/Unit 128/);
 await loc("#unit").fill("130");await loc("#unit").press("Enter");
 assert.equal(await loc("#unit").inputValue(),"128");
 await page.evaluate(()=>document.querySelectorAll("details").forEach(d=>d.open=true));
 await loc("#connect").click();
 assert.equal(await loc("#wrow").inputValue(),"128");
 assert.equal(await loc("#wlayer").inputValue(),"3");
 for(const key of ['up','q','k','v','o','bias','read','embedding','temperature','down']){
   await loc("#matrix").selectOption(key);
   for(const input of ["#wrow","#wcol"]){
     if(!await loc(input).isVisible())continue;
     await loc(input).fill(await loc(input).getAttribute("max"));await loc(input).press("Enter");
   }
   assert.ok(+await loc("#paramValue").innerText()>=0,key);
 }
 await page.reload();
 await checkStart();
 for(const w of [1250,1024,951,900,812,801,800,740,701,700,651,611,610,480,391,390,360,320]){
   await page.setViewportSize({width:w,height:844});
   await page.emulateMedia({colorScheme:w<=480?'dark':'light'});
   await page.evaluate(()=>document.querySelectorAll("details").forEach(d=>d.open=true));
   assert.ok(await page.evaluate(()=>{
     function luminance(rgb){
       return rgb.match(/\d+/g).slice(0,3).reduce((sum,s,i)=>{
         const x=Number(s)/255;
         return sum+[0.2126,0.7152,0.0722][i]*(x<=0.04045?x/12.92:((x+0.055)/1.055)**2.4);
       },0);
     }
     return [...document.querySelectorAll('button[aria-pressed=true]')].every(b=>{
       const style=getComputedStyle(b);
       const a=luminance(style.color), c=luminance(style.backgroundColor);
       return (Math.max(a,c)+0.05)/(Math.min(a,c)+0.05)>=4.5;
     });
   }),"Low contrast in selected buttons at "+w);
   assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true,"Overflow "+w);
   assert.equal(await page.evaluate(()=>[...document.querySelectorAll('button,select,td,th')].filter(e=>e.clientWidth+1<e.scrollWidth).map(e=>e.innerText).join(',')),'','Clipped control '+w);
   if(w===390 && process.env.PREVIEW) {
    await page.evaluate(()=>document.querySelectorAll("details").forEach(d=>d.open=false));
    await page.screenshot({path:path.join(process.env.PREVIEW,"narrow.png"),fullPage:true});
   }
 }
 assert.deepEqual(errors,[]);
 console.log("All cases, interaction checks and viewport sizes passed.");
 } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
