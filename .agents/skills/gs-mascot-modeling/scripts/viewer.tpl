<!doctype html><html lang=ja><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Mascot</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#433744;background:#fffaf8;font:14px system-ui;display:grid;grid-template-columns:1fr 320px;height:100dvh}main{position:relative;background:radial-gradient(ellipse,#fff 25%,#ffe9e8)}canvas{width:100%;height:100%;position:absolute;touch-action:none;cursor:grab}aside{padding:24px;overflow:auto}h1{margin:0;font:italic bold 36px Georgia;color:#d05270}small{letter-spacing:2px;color:#946678}button{font:inherit;border:none;padding:10px 13px;background:#f8e6e6;color:inherit;border-radius:16px;cursor:pointer;margin:3px 1px}button:hover,.on{background:#c34c67;color:white}label{display:flex;justify-content:space-between;margin:13px 0}input{accent-color:#cb506e;width:64%}p{border-top:1px solid #efdadc;padding-top:14px;font-weight:bold}footer{position:absolute;bottom:12px;text-align:center;width:100%;color:#866477;pointer-events:none;font-size:12px}@media(max-width:720px){body{grid-template-columns:auto;grid-template-rows:54dvh 46dvh}aside{padding:12px 22px}h1{font-size:24px}}
</style><main><canvas id=c></canvas><footer>ドラッグで回転　·　ホイールで拡大</footer></main><aside><small>GAUSSIAN SPLAT</small><h1 id="titleText">Mascot</h1>
<p>表情</p><div id=presets></div><div id=face></div><p>ポーズ</p><div id=pose></div>
<button id=play>▶ 再生</button><button id=reset>リセット</button><p>向き</p><div id=views></div></aside>
<script>
const rig=RIGDATA,raw=Uint8Array.from(atob('BASE64DATA'),x=>x.charCodeAt(0)),N=raw.length/24
const D=new DataView(raw.buffer),P=new Float32Array(N*4),V=P.slice(),C=new Uint8Array(N*4),G=new Uint16Array(N),BID=new Uint16Array(N)
const idx=new Uint32Array(N),key=new Uint16Array(N),hist=new Uint32Array(4096)
for(let i=0;i<N;i++){
 let k=i*24
 for(let j=0;j<4;j++){P[i*4+j]=D.getFloat32(k+4*j,true);C[i*4+j]=raw[k+16+j]}
 G[i]=D.getUint16(k+20,true);BID[i]=D.getUint16(k+22,true)
}
const keys={}
for(const [name,k] of Object.entries(rig.keys)){
 const data=Uint8Array.from(atob(k.bytes),v=>v.charCodeAt(0))
 keys[name]=[new Uint32Array(data.buffer),new Float32Array(data.buffer)]
}
titleText.textContent=rig.name
let gl=c.getContext('webgl2',{alpha:true,preserveDrawingBuffer:true}),prog=gl.createProgram()
function shader(type,src){let s=gl.createShader(type);gl.shaderSource(s,'#version 300 es\nprecision highp float;\n'+src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));gl.attachShader(prog,s)}
shader(gl.VERTEX_SHADER,'layout(location=0) in vec4 pos;layout(location=1) in vec4 col;uniform vec3 view;out vec4 color;out float depth;void main(){gl_Position=vec4(pos.xy*view.xy,0.,1.);gl_PointSize=max(2.,pos.w*view.z);color=col;depth=.5+pos.z/620.;}')
shader(gl.FRAGMENT_SHADER,'in vec4 color;in float depth;layout(location=0) out vec4 f;layout(location=1) out vec4 dep;void main(){vec2 d=gl_PointCoord-.5;float a=color.a*exp(-18.*dot(d,d));f=vec4(color.rgb*a,a);dep=vec4(depth*a,0.,0.,a);}')
gl.linkProgram(prog);gl.useProgram(prog);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA)
const fb=gl.createFramebuffer(),textures=[gl.createTexture(),gl.createTexture()]
let post=gl.createProgram(),mainProgram=prog;prog=post
shader(gl.VERTEX_SHADER,'out vec2 uv;void main(){uv=vec2(gl_VertexID==1?2.:0.,gl_VertexID==2?2.:0.);gl_Position=vec4(2.*uv-1.,0.,1.);}')
shader(gl.FRAGMENT_SHADER,`in vec2 uv;out vec4 res;uniform sampler2D pic;uniform sampler2D dep;uniform vec2 delta;
void main(){
vec4 a=texture(pic,uv);float d=texture(dep,uv).r/max(.01,a.a);float edge=0.;
for(int i=0;i<8;i++){float t=float(i)*.785398;vec2 p=uv+delta*vec2(cos(t),sin(t));vec4 z=texture(dep,p);edge=max(edge,smoothstep(.035,.081,z.r/max(.01,z.a)-d)*z.a);edge=max(edge,smoothstep(.36,.85,z.a-a.a));}
float line=edge*.88;res=mix(a,vec4(.19,.077,.12,1.),line);
}`)
gl.linkProgram(post);prog=mainProgram
let width=0,height=0
function begin(W,H){
gl.useProgram(prog);gl.bindFramebuffer(gl.FRAMEBUFFER,fb);gl.enable(gl.BLEND)
if(width===W&&height===H)return
width=W;height=H
textures.forEach((tex,i)=>{gl.activeTexture(gl.TEXTURE0+i);gl.bindTexture(gl.TEXTURE_2D,tex);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);for(let k of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,k,gl.CLAMP_TO_EDGE);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,W,H,0,gl.RGBA,gl.UNSIGNED_BYTE,null);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0+i,gl.TEXTURE_2D,tex,0)})
gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1])
}
function end(scale){
gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.useProgram(post);gl.disable(gl.BLEND)
gl.uniform1i(gl.getUniformLocation(post,'dep'),1);gl.uniform2f(gl.getUniformLocation(post,'delta'),2.25*scale/width,2.25*scale/height);gl.drawArrays(gl.TRIANGLES,0,3)
}

function buffer(i,t){let b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,4,t,true,0,0);return b}
let vb=buffer(0,gl.FLOAT),cb=buffer(1,gl.UNSIGNED_BYTE),ib=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ib)
let lastPose;let yaw=0,pitch=0,zoom=1,running=false,sl=[],dirty=true
function slider(parent,name,min=0,max=1,val=0){let l=document.createElement('label');l.innerHTML=name+'<input type=range step=.01>';let s=l.lastChild;Object.assign(s,{min,max,value:val,oninput:()=>{stopAnim();dirty=true}});parent.append(l);sl.push(s)}
function btn(parent,name,fn){let b=document.createElement('button');b.textContent=name;b.onclick=fn;parent.append(b)}
;['正面','斜め','横','背面'].forEach((n,i)=>btn(views,n,()=>{yaw=[0,-.7854,-Math.PI/2,Math.PI][i];pitch=0;dirty=true}))
c.onpointerdown=e=>c.setPointerCapture(e.pointerId)
c.onpointermove=e=>{if(c.hasPointerCapture(e.pointerId)){yaw+=e.movementX*.009;pitch=Math.max(-1.55,Math.min(1.55,pitch+e.movementY*.009));dirty=true}}
c.onwheel=e=>{e.preventDefault();zoom=Math.min(3,Math.max(.5,zoom*Math.exp(-.001*e.deltaY)));dirty=true}
onresize=()=>dirty=true

const names=Object.keys(rig.controls)
for(const name of names)slider(keys[name]?face:pose,name,...rig.controls[name])
function set(values){names.forEach((name,i)=>sl[i].value=values[name]||0);dirty=true}
function stopAnim(){running=false;play.textContent='▶ 再生';play.className=''}
for(const [name,values] of Object.entries(rig.presets))btn(presets,name,()=>{stopAnim();set(values)})
play.onclick=()=>{if(running)stopAnim();else{running=true;play.textContent='Ⅱ 停止';play.className='on'}}
reset.onclick=()=>{stopAnim();yaw=pitch=0;zoom=1;set({})}
function matrix(b,val,parent){
 let t=val[b.control],a=t*b.degrees[+(t>=0)]*Math.PI/180,c=Math.cos(a),s=Math.sin(a),d=1-c,[x,y,z]=b.axis
 let m=[c+d*x*x,d*x*y-z*s,d*x*z+y*s,d*y*x+z*s,c+d*y*y,d*y*z-x*s,d*z*x-y*s,d*z*y+x*s,c+d*z*z]
 const dot=(r,v)=>m[3*r]*v[0]+m[3*r+1]*v[1]+m[3*r+2]*v[2]
 let tr=b.pivot.map((e,i)=>e-dot(i,b.pivot)+b.lift[i]*Math.max(a,0))
 if(!parent)return m.concat(tr)
 let out=new Float64Array(12)
 for(let i=0;i<3;i++)for(let j=0;j<3;j++){
   let q=parent[i*3+j]
   for(let k=0;k<3;k++)out[i*3+k]+=q*m[j*3+k]
   out[i+9]+=q*tr[j]
 }
 for(let i=0;i<3;i++)out[i+9]+=parent[i+9]
 return out
}
function surface(t,q,i){
 let x=Math.max(0,Math.min(t.map[0].length-1.0001,(q[i]-t.origin[0])/t.step[0]))
 let z=Math.max(0,Math.min(t.map.length-1.0001,(q[i+2]-t.origin[1])/t.step[1]))
 let u=x|0,v=z|0,f=x-u,h=z-v,r=t.map[v],l=t.map[v+1]
 return (1-h)*(r[u]*(1-f)+r[u+1]*f)+h*(l[u]*(1-f)+l[u+1]*f)
}
const seq=rig.animation
function draw(ms){
 requestAnimationFrame(draw)
 if(!dirty&&!running)return
 dirty=false
 if(running){
   let t=ms*rig.fps/1000%seq.reduce((a,b)=>a+b[1],0),i=0
   while(t>=seq[i][1])t-=seq[i++][1]
   let a=rig.presets[seq[i][0]],b=rig.presets[seq[(i+1)%seq.length][0]],f=.5-.5*Math.cos(Math.PI*t/seq[i][1])
   set(Object.fromEntries(names.map(n=>[n,(a[n]||0)*(1-f)+(b[n]||0)*f])))
 }
 const val=Object.fromEntries(names.map((n,i)=>[n,+sl[i].value]))
 V.set(P)
 for(let [name,[ids,ds]] of Object.entries(keys)){
   if(val[name])for(let i=0;i<ids.length;i+=4)for(let k=0;k<3;k++)V[4*ids[i]+k]+=ds[i+1+k]*val[name]
 }
 for(let t of rig.surfaces)for(let i=t.range[0]*4;i<t.range[1]*4;i+=4)V[i+1]+=surface(t,V,i)-surface(t,P,i)
 for(let rule of rig.visibility){
   let a=Math.min(1,(1-val[rule.control])/rule.fade)
   for(let [n,alpha] of [[rule.open,a],[rule.line,1-a]]){
     const g=Object.values(rig.parts)[n]
     for(let i=g.start;i<g.stop;i++)C[4*i+3]=Math.round(alpha*250)
   }
 }
 let matrices=Object.create(null)
 let mats=rig.bones.map(b=>matrices[b.name]=matrix(b,val,matrices[b.parent]))
 let A=Math.cos(yaw),B=Math.sin(yaw),E=Math.cos(pitch),F=Math.sin(pitch)
 hist.fill(0)
 for(let i=0,j=0;i<N;i++,j+=4){
   let m=mats[BID[i]],x=V[j],y=V[j+1],z=V[j+2]
   let X=500*(m[0]*x+m[1]*y+m[2]*z+m[9]),Z=-500*(m[3]*x+m[4]*y+m[5]*z+m[10]),Y=500*(m[6]*x+m[7]*y+m[8]*z+m[11]-.5)
   let depth=Z*A-X*B
   V[j]=X*A+Z*B;V[j+1]=Y*E-depth*F;V[j+2]=depth*E+Y*F;V[j+3]=P[j+3]*500
   hist[key[i]=Math.max(0,Math.min(4095,2048+Math.round(V[j+2]*4)))]++
 }
let n=0;for(let i=0;i<4096;i++){let a=hist[i];hist[i]=n;n+=a}
for(let i=0;i<N;i++)idx[hist[key[i]]++]=i
let W=Math.round(c.clientWidth*devicePixelRatio),H=Math.round(c.clientHeight*devicePixelRatio);if(c.width!=W||c.height!=H){c.width=W;c.height=H}
begin(W,H);gl.viewport(0,0,W,H);gl.clear(gl.COLOR_BUFFER_BIT)
let scale=zoom*Math.min(W/(500*rig.span),H/(500*rig.span));gl.uniform3f(gl.getUniformLocation(prog,'view'),2*scale/W,2*scale/H,6*scale)
gl.bindBuffer(gl.ARRAY_BUFFER,vb);gl.bufferData(gl.ARRAY_BUFFER,V,gl.DYNAMIC_DRAW);gl.bindBuffer(gl.ARRAY_BUFFER,cb);gl.bufferData(gl.ARRAY_BUFFER,C,gl.DYNAMIC_DRAW);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,idx,gl.DYNAMIC_DRAW);gl.drawElements(gl.POINTS,N,gl.UNSIGNED_INT,0);end(scale)
}requestAnimationFrame(draw)
</script></html>
