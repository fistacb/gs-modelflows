// node capture.cjs VIEWER OUT [--reaction] [--strengths=0,.18,.38,.62,.88,1.3] [--views=01234567]
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL}=require('node:url')
const [viewer,out,...flags]=process.argv.slice(2)
const option=(k,d)=>flags.find(s=>s.startsWith('--'+k+'='))?.split('=')[1]??d
async function capture(){
 const strengths=option('strengths','0,.18,.38,.62,.88,1.3').split(',').map(Number)
 const views=[...option('views','01234567')].map(Number),reaction=flags.includes('--reaction')
 if(!viewer||!out||!views.length||views.some(x=>!Number.isInteger(x)||x<0||x>7)||new Set(views).size!==views.length||
 strengths.length!==6||strengths[0]!==0||strengths.some((v,i)=>!Number.isFinite(v)||(i&&v<=strengths[i-1]))||
 flags.some(x=>!/^--(views=|strengths=|reaction$)/.test(x)))throw Error('Check viewer, output, strengths and views')
 let pw
 try{pw=require('playwright')}catch{pw=require(path.join(require('node:os').homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'))}
 const browser=await pw.chromium.launch({channel:process.env.PW_CHANNEL||'chrome',args:['--enable-unsafe-swiftshader']})
 try{
  const page=await browser.newPage(),errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  await page.goto(pathToFileURL(path.resolve(viewer)).href)
  if(!await page.evaluate(()=>typeof poseWind==='function'&&typeof shot==='function'))throw Error('Missing poseWind or shot adapter')
  fs.mkdirSync(out)
  for(let l=0;l<=(reaction?6:5);l++){
   for(let i=0;i<(l?8:1);i++){
    await page.evaluate(([i,s,r])=>poseWind(i,s,r),[i,strengths[Math.min(l,5)],Number(l===6)])
    for(const j of views){
     const encoded=await page.evaluate(j=>shot(j),j)
     if(errors.length)throw Error(errors[0])
     const bytes=Buffer.from(encoded,'base64')
     if(bytes.toString('ascii',8,12)!=='WEBP')throw Error('shot must return raw WebP base64')
     fs.writeFileSync(path.join(out,[j,i,l].join('')+'.webp'),bytes)
    }
   }
   console.log('done',l)
  }
  fs.writeFileSync(path.join(out,'capture.json'),JSON.stringify({strengths,views,reaction},null,2))
 }finally{await browser.close()}
}
capture().catch(e=>{console.error(e.message.slice(0,500));process.exitCode=1})
