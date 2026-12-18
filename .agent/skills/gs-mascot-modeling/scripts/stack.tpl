<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sprite Stack</title>
<style>
body{margin:0;display:grid;place-content:center;min-height:100dvh;background:#f4f9fb;color:#193748;font:15px system-ui}main{display:flex;gap:30px;align-items:center}canvas{width:min(60vw,76vh,720px);image-rendering:pixelated;background:#e1f1f2;border-radius:24px;touch-action:none;cursor:grab}aside{width:260px}label{display:flex;justify-content:space-between;margin:15px 0}input{width:60%;accent-color:#327478}button,select{padding:10px;border:none;border-radius:12px;font:inherit;background:#d6e9ea;color:inherit}button{cursor:pointer}button.on{color:white;background:#28666b}h2{letter-spacing:-1px}@media(max-width:730px){main{flex-direction:column;gap:6px}canvas{width:min(94vw,50vh)}h2{margin:6px 0}aside{width:min(370px,90vw)}}
</style><main><canvas id="c"></canvas><aside><small>SPRITE STACK</small><h2 id="titleText"></h2>
<select id="view"><option>照明</option><option>元色</option><option>法線</option><option>深度</option></select>
<button id="play" class="on">再生</button> <button id="spin">回転</button>
<label>コマ<input type="range" id="frame" min="0" value="0"></label>
<label>向き<input type="range" id="yaw" min="0" max="359" value="0"></label>
<label>見下ろし<input type="range" id="tilt" min="0" max="75" value="6"></label>
<label>光の方向<input type="range" id="sun" min="-180" max="180" value="-42"></label>
<label>光の高さ<input type="range" id="high" min="-80" max="90" value="32"></label>
<button id="point">点光源</button> <button id="orbit">光源を回す</button></aside></main>
<script>
const cfg=CONFIG,frames=cfg.data.map(b=>Uint8Array.from(atob(b),x=>x.charCodeAt(0)))
const w=cfg.layers,n=c.width=c.height=Math.ceil(1.28*w/2)*2,ctx=c.getContext('2d')
const pix=ctx.createImageData(n,n),depth=new Float32Array(n*n),id=new Int32Array(n*n)
frame.max=frames.length-1
titleText.textContent=cfg.name
const active=b=>b.classList.contains('on')
for(const b of [play,spin,point,orbit])b.onclick=()=>b.classList.toggle('on')
frame.oninput=()=>play.classList.remove('on')
yaw.oninput=()=>spin.classList.remove('on')
sun.oninput=()=>orbit.classList.remove('on')
c.onpointerdown=e=>{c.setPointerCapture(e.pointerId);yaw.oninput()}
c.onpointermove=e=>{if(c.hasPointerCapture(e.pointerId))yaw.value=(+yaw.value-e.movementX+360)%360}
let last=0,phase=0,stamp=''
function draw(t){
 requestAnimationFrame(draw)
 let dt=Math.min(80,t-last)/1000;last=t
 if(active(play)){phase=(phase+dt*cfg.fps)%frames.length;frame.value=Math.floor(phase)}else phase=+frame.value
 if(active(spin))yaw.value=(+yaw.value+Math.max(1,Math.round(48*dt)))%360
 if(active(orbit))sun.value=(+sun.value+Math.max(1,Math.round(48*dt))+180)%360-180
 let state=[frame.value,yaw.value,tilt.value,sun.value,high.value,view.selectedIndex,active(point)].join(',')
 if(state===stamp)return
 stamp=state
 let rad=Math.PI/180,a=yaw.value*rad,e=tilt.value*rad,A=Math.cos(a),B=Math.sin(a),C=Math.cos(e),D=Math.sin(e)
 let d=frames[+frame.value]
 depth.fill(-2*w);id.fill(-1);pix.data.fill(0)
 for(let k=0;k<d.length;k+=9){
  let x=d[k]-w/2,y=d[k+1]-w/2,z=d[k+2]-w/2,f=B*x+A*y
  let px=Math.round(A*x-B*y+n/2),py=Math.round(D*f-C*z+n/2),h=C*f+D*z
  if(px<0||px>=n-1||py<0||py>=n-1)continue
  for(let l=0;l<4;l++){
   let j=py*n+px+(l&1)+(l>>1)*n,v=h-l*.35
   if(v>depth[j]){depth[j]=v;id[j]=k}
  }
 }
 let l=sun.value*rad,h=high.value*rad,L=Math.sin(l)*Math.cos(h),M=Math.sin(h),N=Math.cos(l)*Math.cos(h)
 const isPoint=active(point)
 for(let j=0;j<n*n;j++){
  let k=id[j],i=j*4
  if(k<0)continue
  let x=d[k+6]/127.5-1,y=d[k+7]/127.5-1,z=d[k+8]/127.5-1,f=x*B+y*A
  let X=x*A-y*B,Y=z*C-f*D,Z=f*C+z*D
  let u=L,v=M,s=N,r=1
  if(isPoint){u-=(j%n-n/2)/w;v+=(Math.floor(j/n)-n/2)/w;s-=depth[j]/w;r=Math.hypot(u,v,s)}
  let light=Math.sqrt(.48+.83*Math.max(0,(u*X+v*Y+s*Z)/r)/(isPoint?.5+.6*r*r:1))
  for(let b=0;b<3;b++){
   let value=d[k+3+b]
   if(view.selectedIndex===0)value*=light
   if(view.selectedIndex===2)value=([X,Y,Z][b]+1)*127.5
   if(view.selectedIndex===3)value=255*(.5+depth[j]/w)
   pix.data[i+b]=value
  }
  pix.data[i+3]=255
 }
 ctx.putImageData(pix,0,0)
}
requestAnimationFrame(draw)
</script></html>
