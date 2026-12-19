const fs=require('fs'),simulator=require('./solver.js')
const load=(f,T)=>new T(Uint8Array.from(fs.readFileSync(f)).buffer)
const data=JSON.parse(fs.readFileSync('job.json','utf8'))
const sim=simulator(data.cfg,data.scene,load('rest',Float32Array),load('owner',Int32Array),load('free',Float32Array),load('solid',Uint8Array))
let stats=[]
for(let i=0;i<data.times.length;i++){
 const p=sim.advance(data.times[i],data.posed?load('p'+i,Float32Array):undefined)
 if(!p.every(Number.isFinite))throw Error('Nonfinite')
 fs.writeFileSync('x'+i,p)
 stats.push(sim.groups.map(g=>({group:g.k,quat:g.rot,contacts:g.contacts||0})))
}
fs.writeFileSync('stats.json',JSON.stringify(stats))
