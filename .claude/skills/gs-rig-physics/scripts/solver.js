'use strict';
function simulator(cfg,scene,rest,owner,free,solid) {
 const keys=Object.keys(cfg.groups), wind=scene.environment.wind,G=scene.environment.gravity/9.81
 const ok=(n,lo,hi)=>Number.isFinite(n)&&n>=lo&&n<=hi
 function need(x,s){if(!x)throw Error(s)}
 const triple=a=>Array.isArray(a)&&a.length===3&&a.every(Number.isFinite)
 need(scene.version===1&&ok(G,0,4)&&triple(wind.direction)&&ok(wind.strength,0,3)&&ok(wind.turbulence,0,1),'environment')
 need(scene.gusts.every(g=>ok(g.start,0,36000)&&ok(g.strength,0,3)&&ok(g.duration,.001,36000)),'gusts')
 for(const k of Object.keys(scene.simulation))need(keys.includes(k),'Unknown group '+k)
 const groups=keys.map((k,n)=>{
  const g=cfg.groups[k]
  need(['kinematic','cloth','spring','rigid','manual'].includes(g.mode)&&typeof scene.simulation[k]==='boolean','mode / enable '+k)
  need(ok(g.frequency,.1,7)&&ok(g.damping,.1,1.5)&&ok(g.limit,0,.6)&&ok(g.windGain,0,1)&&ok(g.inertia,0,1)&&triple(g.pivot),'parameters '+k)
  if(g.mode==='manual')need(triple(scene.manual[k]),'manual '+k)
  const ids=[],root=[]
  let min=Infinity
  for(let i=0;i<owner.length;i++)if(owner[i]===n){
    ids.push(i)
    let d=(rest[i*3]-g.pivot[0])**2+(rest[i*3+1]-g.pivot[1])**2+(rest[i*3+2]-g.pivot[2])**2
    if(d<min){root[0]=i;min=d}
  }
  need(ids.length===g.points,'bindings '+k)
  return {k,g,ids,root:root[0],nodes:Array.from({length:g.mode==='cloth'?4:1},()=>({x:[0,0,0],v:[0,0,0]})),lift:0,rot:[1,0,0,0],last:null}
 })
 const walls=[];for(let i=0;i<owner.length;i++)if(solid[i])walls.push(i)
 const out=new Float32Array(rest.length)
 let tick=0
 function advance(seconds,pts=rest){
  need(Number.isFinite(seconds)&&seconds>=0&&seconds<=3600&&seconds*120>=tick-1e-6,'time')
  out.set(pts)
  const steps=Math.floor(seconds*120+1e-6)-tick
  const grid=new Set(),cell=.005
  const key=i=>(Math.floor(pts[i*3]/cell)*4096+Math.floor(pts[i*3+1]/cell))*4096+Math.floor(pts[i*3+2]/cell)
  if(pts!==rest)for(const i of walls)grid.add(key(i))
  for(let b of groups){
   const {g,k,ids,root,nodes}=b
   b.rot=[1,0,0,0]
   if(!scene.simulation[k]||g.mode==='kinematic')continue
   let contact=0
   if(g.mode==='cloth'&&grid.size)for(const i of ids)if(free[i]>.24&&grid.has(key(i)))contact++
   b.contacts=contact
   const at=g.pivot.map((v,j)=>v+pts[root*3+j]-rest[root*3+j])
   const vel=at.map((v,j)=>b.last&&steps?(v-b.last[j])*120/steps:0)
   b.last=at
   for(let s=1;s<=steps;s++){
    const time=(tick+s)/120
    let power=wind.strength
    for(let e of scene.gusts){
     const u=(time-e.start)/e.duration
     if(u>=0&&u<=1)power+=e.strength*Math.sin(Math.PI*u)**2
    }
    power*=1+wind.turbulence*(.58*Math.sin(time*5.13)+.42*Math.sin(time*8.77))
    const dir=wind.direction,len=Math.hypot(...dir)||1
    const w=2*Math.PI*g.frequency*Math.sqrt(Math.max(.2,G))
    b.lift+=(Math.min(1,contact/12)-b.lift)*(contact?.16:.043)
    for(let l=0;l<nodes.length;l++)for(let j=0;j<3;j++){
     const node=nodes[l],f=(l+1)/nodes.length
     let force=g.windGain*power*(dir[j]/len+(j===2?.19*Math.hypot(dir[0],dir[1])/len:0))
     force-=g.inertia*Math.max(-1,Math.min(1,vel[j]*4))
     if(j===2)force+=b.lift*(g.contactLift??.09)
     let target=(force*f+(l?nodes[l-1].x[j]*.38:0))/(1+.45*(G-1))
     target=Math.max(-g.limit,Math.min(g.limit,target))
     node.v[j]+=(w*w*(target-node.x[j])-2*g.damping*w*node.v[j])/120
     node.x[j]+=node.v[j]/120
    }
   }
   if(g.mode==='manual')nodes[0].x=scene.manual[k].map(x=>Math.max(-g.limit,Math.min(g.limit,x)))
   if(g.mode==='rigid'){
    let ax=nodes[0].x[1]*6,ay=-nodes[0].x[0]*6
    if(ax===0&&ay===0)continue
    let a=Math.cos(ax/2),b1=Math.sin(ax/2),c=Math.cos(ay/2),d=Math.sin(ay/2)
    b.rot=[a*c,b1*c,a*d,-b1*d]
    for(let i of ids){
     let x=pts[3*i]-at[0],y=pts[3*i+1]-at[1],z=pts[3*i+2]-at[2]
     let h=y*Math.sin(ax)+z*Math.cos(ax)
     out[3*i]=at[0]+x*Math.cos(ay)+h*Math.sin(ay)
     out[3*i+1]=at[1]+y*Math.cos(ax)-z*Math.sin(ax)
     out[3*i+2]=at[2]+h*Math.cos(ay)-x*Math.sin(ay)
    }
   }else for(let i of ids){
    let f=free[i]*nodes.length,l=Math.min(nodes.length-1,Math.floor(f)),u=f-l
    for(let j=0;j<3;j++){
     let a=l?nodes[l-1].x[j]:0
     out[3*i+j]+=a+(nodes[l].x[j]-a)*u
    }
   }
  }
  tick+=steps
  return out
 }
 return {advance,groups}
}
if(typeof module!=='undefined')module.exports=simulator
