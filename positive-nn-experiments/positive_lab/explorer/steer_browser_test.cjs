/* Offline smoke test. Requires an installed Playwright and its Chromium. */
const assert=require("node:assert/strict");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const {chromium}=require(process.env.PLAYWRIGHT_CORE || "playwright-core");
const file=pathToFileURL(path.resolve(__dirname,"../../NAME_EXPLORER.html")).href;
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
 const names = id => loc("#"+id+" .answers strong").allTextContents();
 const checkStart = async()=>{
   assert.equal(await loc("#pair").inputValue(),"1");
   assert.equal(await loc("#seed").inputValue(),"401");
   assert.deepEqual(await names("a"),["apple","banana"]);
   assert.deepEqual(await names("b"),["apple","bell"]);
   assert.match(await loc("#comparison").textContent(),/96\.92%.*94\.44%/);
   assert.equal(await loc("#coords tr.focus").count(),8);
 };
 await checkStart();
 assert.equal(await loc("#mode option").count(),9);
 assert.equal(await loc("#seed option").count(),5);
 assert.equal(await loc("#coords tr").count(),48);
 assert.match(await loc("#a .story").innerText(),/Nina put away the banana/);
 assert.match(await loc("#b .story").innerText(),/Kai put away the banana/);
 if(process.env.PREVIEW) await page.screenshot({path:path.join(process.env.PREVIEW,"desktop.png"),fullPage:true});
 await loc("#miss").click();
 assert.notEqual(await loc("#pair").inputValue(),"1");
 assert.doesNotMatch(await loc("#outcome").innerText(),/^Both answers follow/);
 await loc("#pair").fill("1");
 await loc("#pair").press("Enter");
 await checkStart();
 await loc("#previous").click();
 assert.equal(await loc("#pair").inputValue(),"500");
 await loc("#next").click();
 await checkStart();
 for(const bad of ["0","501","-1","2.3",""]){
   await loc("#pair").fill(bad);
   await loc("#pair").press("Enter");
   await checkStart();
 }
 for(const [mode,k] of Object.entries({clean:0,direct:0,boost:8,rotate:8,absent:8,four:4,half:8,one:8,full:48})){
   await loc("#mode").selectOption(mode);
   assert.equal(await loc("#coords tr.focus").count(),k);
   if(mode==="clean"){
     assert.equal(await loc("#miss").isDisabled(),true);
     assert.deepEqual(await names("a"),["apple","apple"]);
     assert.deepEqual(await names("b"),["apple","apple"]);
   }
   if(mode==="direct"){
     assert.match(await loc("#question").textContent(),/Hugo → Nina/);
     assert.deepEqual(await names("b"),["apple","bell"]);
   }
 }
 await loc("#mode").selectOption("boost");
 await loc('#model button[data-rule="free"]').click();
 assert.equal(await loc("#comparison .chosen").first().innerText(),"Signed");
 await loc("#seed").selectOption("431");
 assert.equal(await loc('#seeds button[aria-pressed="true"]').innerText(),"431");
 await loc("#seeds button").last().click();
 assert.equal(await loc("#seed").inputValue(),"457");
 assert.ok((await loc('#coords').textContent()).includes('−'));
 await page.reload();
 await checkStart();
 for(const w of [1250,1024,900,881,812,740,701,700,651,640,480,390,360,320]){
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
