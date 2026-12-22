/* Offline smoke test. Requires an installed Playwright and its Chromium. */
const assert=require("node:assert/strict");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const {chromium}=require(process.env.PLAYWRIGHT_CORE || "playwright-core");
const file=pathToFileURL(path.resolve(__dirname,"../../WORD_EXPLORER.html")).href;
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
 const left=page.locator(".trace").first();
 const right=page.locator(".trace").last();
 const after=async model=>model.locator(".pred b").innerText();
 assert.equal(await page.locator('#noun option').count(),25);
 assert.equal(await page.locator('#word option').count(),62);
 assert.equal(await page.locator('#seed option').count(),5);
 assert.equal(await page.locator('#values tr').count(),48);
 assert.equal(await page.locator('#values tr.hit').count(),8);
 const first=await after(left);
 console.log("Default story",await page.locator("#story").innerText(),"after edit",first,await after(right));
 assert.equal(await after(right),"cherry");
 if(process.env.PREVIEW) await page.screenshot({path:path.join(process.env.PREVIEW,"desktop.png"),fullPage:true});
 await page.locator('#swap').click();
 assert.notEqual(await page.locator('#expected strong').innerText(),'cherry');
 await page.locator('#ask button').nth(1).click();
 assert.equal(await page.locator('#expected strong').innerText(),'cherry');
 assert.equal(await after(right),'cherry');
 await page.locator('#edit button').nth(1).click();
 assert.equal(await after(left),'cherry');
 await page.locator('#size button').nth(1).click();
 assert.equal(await page.locator('#values .hit').count(),4);
 await page.locator('#size button').first().click();
 assert.equal(await page.locator('#values .hit').count(),0);
 await page.locator('details').filter({has:page.locator('#inspect')}).locator('summary').click();
 await page.locator('#inspect').selectOption("free");
 await page.locator('#word').selectOption("0");
 assert.ok((await page.locator('#values').textContent()).includes('−'));
 await page.locator('#seedlist button').last().click();
 assert.equal(await page.locator('#seed').inputValue(),"457");
 await page.locator('#size button').last().click();
 await page.locator('#edit button').first().click();
 for (let i=0;i<25;i++) {
   await page.locator('#noun').selectOption(String(i));
   assert.equal(await page.locator('#expected strong').innerText(),await page.locator('#noun option:checked').innerText());
   assert.equal(await after(right),await page.locator('#expected strong').innerText());
 }
 await page.reload();
 for(const w of [1250,900,812,700,651,640,480,390,360,320]){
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
