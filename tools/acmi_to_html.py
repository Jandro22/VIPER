"""acmi_to_html.py - self-contained replay viewer (our own lightweight renderer; no Godot / Tacview needed).
Parses a .acmi written by libviper and emits one HTML file: chase-camera 3D wireframe view + top-down map,
play/pause/scrub, trails. usage: python tools/acmi_to_html.py in.acmi out.html"""
import json
import math
import re
import sys

REF_LAT, REF_LON = 36.2, -115.0
ATTR = {"roll": 3, "pitch": 4, "yaw": 5}


def parse(path):
    frames, cur, names, types = [], None, {}, {}
    for line in open(path):
        line = line.strip()
        if line.startswith("#"):
            cur = {"t": float(line[1:]), "o": []}
            frames.append(cur)
            continue
        m = re.match(r"([0-9a-f]+),T=([^,]+)(.*)", line)
        if not m or cur is None:
            continue
        oid = int(m.group(1), 16)
        f = [float(x) if x else 0.0 for x in m.group(2).split("|")]
        lon, lat, alt = f[0], f[1], f[2]
        x = (lat - REF_LAT) * 111320.0
        y = (lon - REF_LON) * 111320.0 * math.cos(math.radians(REF_LAT))
        rec = [oid, round(x, 1), round(y, 1), round(alt, 1)]
        if len(f) >= 6:
            rec += [round(f[3], 1), round(f[4], 1), round(f[5], 1)]
        nm = re.search(r"Name=([^,]+)", m.group(3)); ty = re.search(r"Type=([^,]+)", m.group(3))
        col = re.search(r"Color=([^,]+)", m.group(3))
        if nm: names[oid] = nm.group(1)
        if ty: types[oid] = ty.group(1)
        if col: types[oid] += "|" + col.group(1)
        cur["o"].append(rec)
    return frames, names, types


HTML = """<!doctype html><meta charset=utf-8><title>VIPER replay</title>
<style>body{margin:0;background:#0b1220;color:#cfe;font:13px system-ui}canvas{display:block}#bar{padding:6px 10px;display:flex;gap:12px;align-items:center}
input[type=range]{flex:1}</style><div id=bar><button id=pl>pause</button><input id=sc type=range min=0 value=0><span id=tt></span><label>cam <select id=cam></select></label></div>
<canvas id=c></canvas><script>
const D=__DATA__;const F=D.frames,N=D.names,T=D.types;let i=0,play=true,speed=1;
const cv=document.getElementById('c'),g=cv.getContext('2d');function rs(){cv.width=innerWidth;cv.height=innerHeight-40}rs();onresize=rs;
const sc=document.getElementById('sc');sc.max=F.length-1;const sel=document.getElementById('cam');
const jets=[...new Set(F.flatMap(f=>f.o.filter(o=>o.length>=7).map(o=>o[0])))];jets.forEach(j=>{const o=document.createElement('option');o.value=j;o.text=N[j]||j;sel.add(o)});
document.getElementById('pl').onclick=e=>{play=!play;e.target.textContent=play?'pause':'play'};sc.oninput=()=>{i=+sc.value};
function rot(r,p,y){const cr=Math.cos(r),sr=Math.sin(r),cp=Math.cos(p),sp=Math.sin(p),cy=Math.cos(y),sy=Math.sin(y);
return [[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],[sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]]}
const d2r=Math.PI/180;
function mv(R,v){return [R[0][0]*v[0]+R[0][1]*v[1]+R[0][2]*v[2],R[1][0]*v[0]+R[1][1]*v[1]+R[1][2]*v[2],R[2][0]*v[0]+R[2][1]*v[1]+R[2][2]*v[2]]}
const JET=[[[8,0,0],[-6,0,0]],[[0,0,0],[-3,-4.5,0]],[[0,0,0],[-3,4.5,0]],[[-3,-4.5,0],[-5,0,0]],[[-3,4.5,0],[-5,0,0]],[[-5,0,0],[-6.5,0,-3.5]]];
function draw(){g.fillStyle='#0b1220';g.fillRect(0,0,cv.width,cv.height);const f=F[i];if(!f)return;
const W=cv.width,H=cv.height,vw=W*0.62;
const cam=f.o.find(o=>o[0]==+sel.value&&o.length>=7)||f.o.find(o=>o.length>=7);
if(cam){const [,cx,cy,cz,rl,pt,yw]=cam;const R=rot(0,pt*d2r*0.3,yw*d2r);const back=mv(R,[-60,0,-14]);const eye=[cx+back[0],cy+back[1],cz-back[2]*-1+0];
 const R2=rot(0,0,yw*d2r);const bk=mv(R2,[-70,0,0]);const E=[cx+bk[0],cy+bk[1],cz+22];
 function proj(x,y,z){const dx=x-E[0],dy=y-E[1],dz=z-E[2];const a=-yw*d2r;const fx=dx*Math.cos(a)-dy*Math.sin(a),fy=dx*Math.sin(a)+dy*Math.cos(a);
  const el=-0.18;const fz=dz*Math.cos(el)-fx*Math.sin(el)*0,xx=fx;if(xx<5)return null;const s=vw*0.9/xx;return [vw/2+fy*s,H*0.55-(dz+0.18*xx)*s]}
 g.strokeStyle='#1e3a2a';for(let gx=-4000;gx<=4000;gx+=200){const gx0=Math.round(cx/200)*200+gx;for(let gy=-4000;gy<=4000;gy+=400){}}
 // ground grid
 g.strokeStyle='#17304a';const gs=250,x0=Math.round(cx/gs)*gs,y0=Math.round(cy/gs)*gs;
 for(let a=-12;a<=12;a++){let p1=proj(x0+a*gs,y0-3000,0),p2=proj(x0+a*gs,y0+3000,0);if(p1&&p2){g.beginPath();g.moveTo(...p1);g.lineTo(...p2);g.stroke()}
  p1=proj(x0-3000,y0+a*gs,0);p2=proj(x0+3000,y0+a*gs,0);if(p1&&p2){g.beginPath();g.moveTo(...p1);g.lineTo(...p2);g.stroke()}}
 g.strokeStyle='#bbb';[[0,-22],[2700,-22],[2700,22],[0,22],[0,-22]].forEach((p,k,a)=>{if(k){const p1=proj(a[k-1][0],a[k-1][1],0),p2=proj(p[0],p[1],0);if(p1&&p2){g.beginPath();g.moveTo(...p1);g.lineTo(...p2);g.stroke()}}});
 for(const o of f.o){const col=(T[o[0]]||'').includes('Red')?'#ff6b6b':'#6bd0ff';
  if(o.length>=7){const R=rot(o[4]*d2r,o[5]*d2r,o[6]*d2r);g.strokeStyle=col;g.lineWidth=2;
   for(const [a,b] of JET){const A=mv(R,a),B=mv(R,b);const p1=proj(o[1]+A[0],o[2]+A[1],o[3]-A[2]),p2=proj(o[1]+B[0],o[2]+B[1],o[3]-B[2]);if(p1&&p2){g.beginPath();g.moveTo(...p1);g.lineTo(...p2);g.stroke()}}g.lineWidth=1}
  else{const p=proj(o[1],o[2],o[3]);if(p){g.fillStyle=(T[o[0]]||'').includes('Missile')?'#ffd24a':col;g.beginPath();g.arc(p[0],p[1],(T[o[0]]||'').includes('Missile')?3:5,0,7);g.fill()}}}}
// top-down map
const mx=vw,mw=W-vw;g.fillStyle='#0e1a2c';g.fillRect(mx,0,mw,H);let minx=1e9,maxx=-1e9,miny=1e9,maxy=-1e9;
for(const o of f.o){minx=Math.min(minx,o[1]);maxx=Math.max(maxx,o[1]);miny=Math.min(miny,o[2]);maxy=Math.max(maxy,o[2])}
const span=Math.max(maxx-minx,maxy-miny,3000)*1.2,cxm=(minx+maxx)/2,cym=(miny+maxy)/2,k=Math.min(mw,H)/span;
const mp=(x,y)=>[mx+mw/2+(y-cym)*k,H/2-(x-cxm)*k];
g.strokeStyle='#888';let a=mp(0,-22),b=mp(2700,22);g.strokeRect(Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.abs(b[0]-a[0]),Math.abs(b[1]-a[1]));
for(const o of f.o){const p=mp(o[1],o[2]);const ty=T[o[0]]||'';g.fillStyle=ty.includes('Red')?'#ff6b6b':'#6bd0ff';if(ty.includes('Missile'))g.fillStyle='#ffd24a';g.fillRect(p[0]-2,p[1]-2,o.length>=7?6:4,o.length>=7?6:4)}
g.fillStyle='#cfe';g.fillText('t='+f.t.toFixed(1)+'s   north up',mx+8,16);document.getElementById('tt').textContent='t='+f.t.toFixed(1)+' s';sc.value=i}
function loop(){if(play){i=Math.min(F.length-1,i+speed);if(i>=F.length-1)i=0}draw();requestAnimationFrame(loop)}loop();
</script>"""

if __name__ == "__main__":
    frames, names, types = parse(sys.argv[1])
    data = json.dumps({"frames": frames, "names": {str(k): v for k, v in names.items()}, "types": {str(k): v for k, v in types.items()}})
    open(sys.argv[2], "w").write(HTML.replace("__DATA__", data))
    print(f"wrote {sys.argv[2]} ({len(frames)} frames)")
