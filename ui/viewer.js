"use strict";
const by = id => document.getElementById(id);
const bundle = JSON.parse(by("data").textContent);
const W = 32, H = 24, N = W*H, sec = 1/60;
const fmt = (x, digits=1) => x.toFixed(digits).replace(".",",");
const unit = x => fmt(x,2)+" °C";
const colors = ["#100f32","#2c2265","#592286","#992786","#d83967","#f76445","#ff9f43","#ffdc70","#fff9cb"];
const palette = colors.map(hex => [1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)));
by("lo").nextElementSibling.style.background="linear-gradient(to right,"+colors.join(",")+")";
const dot=(a,b)=>a.reduce((sum,val,j)=>sum+val*b[j],0);
const average=a=>a.reduce((s,x)=>s+x,0)/a.length;

function describe(frames,net) {
  const stats = frames.map((a,i)=>{
    const peak = Math.max(...a), pos=a.indexOf(peak);
    return {i,peak,x:pos%W,y:Math.floor(pos/W),avg:average(a),pred:null};
  });
  if (!net) return stats;
  for(let t=6;t<frames.length;t++) {
    const s=stats[t],p=s.peak;
    function near(f) {
      let sum=0,n=0;
      for(let y=Math.max(0,s.y-1);y<=Math.min(H-1,s.y+1);y++) {
        for(let x=Math.max(0,s.x-1);x<=Math.min(W-1,s.x+1);x++) {
          sum+=f[y*W+x];n++;
        }
      }
      return sum/n;
    }
    const nb=near(frames[t]);
    const feats=[p-nb,Math.abs(p-stats[t-1].peak),Math.max(0,p-stats[t-3].peak),
      Math.max(0,p-stats[t-6].peak),Math.max(0,s.avg-stats[t-6].avg),
      Math.max(0,nb-near(frames[t-3]))];
    const z=feats.map((v,i)=>(v-net.center[i])/net.scale[i]);
    const hidden=net.b.map((b,j)=>Math.tanh(b+dot(z,net.w.map(w=>w[j]))));
    s.pred=p+Math.max(0,Math.expm1(dot(hidden,net.v)+net.c));
  }
  return stats;
}

let record, custom, index=47, limit=90, timer, request=0, pixels=false, point=null;
function status(s) {
  if (s.peak>=limit) return ["Порог достигнут","#ff8384","limit"];
  if (s.pred!==null && s.pred>=limit) return ["Ранний сигнал","#ffac66","forecast"];
  if (s.pred===null) return [record.ref?"Сбор данных":"Только замер","#c2cfe1","observe"];
  return ["Ниже порога","#57e0d3","below"];
}

function error(msg) {
  by("error").textContent=msg;
  by("error").hidden=!msg;
}

async function select(key, at) {
  pause();error("");
  const token=++request;
  const [chip,work]=key.split("/");
  let frames,times,ref,net;
  if (key==="custom") {
    ({frames,times}=custom);
  } else {
    const data=bundle.records[key];
    const bytes=Uint8Array.from(atob(data.data), c=>c.charCodeAt(0));
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
    const delta=new DataView(await new Response(stream).arrayBuffer());
    if(token!==request) return;
    const accum=new Int32Array(N);
    ref=data.ref;
    frames=ref.map((_,t)=>Float64Array.from(accum,(v,i)=>{
      accum[i]=v+delta.getInt16(2*(t*N+i),true);
      return accum[i]/10;
    }));
    times=ref.map((_,t)=>t*sec);
    net=bundle.nets[chip==="i7"?work:"all"];
  }
  const stats=describe(frames,net);
  const lo = 5*Math.floor(Math.min(...frames.map(f=>Math.min(...f)))/5);
  const hi = Math.max(lo+5,5*Math.ceil(Math.max(...stats.map(s=>s.peak))/5));
  record={frames,times,ref,stats,lo,hi,key};
  by("work").value=key;
  by("frame").max=frames.length-1;
  by("threshold").min=ref?30:Math.min(30,lo);
  by("threshold").max=ref?110:Math.max(110,hi);
  by("threshold").value=limit;
  limit=Number(by("threshold").value);
  by("aiLabel").hidden=!ref;
  by("origin").textContent=ref?
    (chip==="i7"?"Проверка на исключённой нагрузке":"Внешняя проверка на другом процессоре")+" · 60 Гц · 100 кадров":
    "Пользовательская запись · модель отключена";
  document.querySelector("h1").textContent=ref?"Нагрев процессора":"Моя термограмма";
  by("lo").textContent=lo+" °C";by("hi").textContent=hi+" °C";
  point=null;
  show(at??Math.min(47,frames.length-1));
}

// Marching squares on the measured grid. Contours are only a visual guide.
function contours(ctx, a, sx, sy, peak) {
  const span=record.hi-record.lo;
  const gap=span>110?25:span>35?10:span>15?5:2;
  ctx.save();
  for(let temp=Math.ceil(Math.min(...a)/gap)*gap;temp<peak;temp+=gap){
    const pts=[];
    ctx.beginPath();
    for(let y=0;y<H-1;y++)for(let x=0;x<W-1;x++){
      const p=y*W+x, ids=[p,p+1,p+W+1,p+W,p],cross=[];
      for(let k=0;k<4;k++){
        const m=ids[k],n=ids[k+1];
        if((a[m]<temp)===(a[n]<temp))continue;
        const r=(temp-a[m])/(a[n]-a[m]);
        const X=(m%W+.5+r*(n%W-m%W))*sx;
        const Y=(Math.floor(m/W)+.5+r*(Math.floor(n/W)-Math.floor(m/W)))*sy;
        cross.push([X,Y]);
      }
      for(let j=0;j+1<cross.length;j+=2){
        ctx.moveTo(...cross[j]);ctx.lineTo(...cross[j+1]);
        if(cross[j][0]>70&&cross[j][0]<W*sx-70&&cross[j][1]>74&&cross[j][1]<H*sy-40)pts.push(cross[j]);
      }
    }
    ctx.strokeStyle="rgba(255,255,255,.36)";ctx.lineWidth=1.5;ctx.stroke();
    if(pts.length>10 && span>=25){
      const [x,y]=pts[Math.floor(pts.length*.45)];
      const text=temp+"°";ctx.font="bold 17px monospace";ctx.textAlign="center";
      ctx.strokeStyle="#1b102e70";ctx.lineWidth=4;ctx.strokeText(text,x,y+5);
      ctx.fillStyle="#fff";ctx.fillText(text,x,y+5);
    }
  }
  ctx.restore();
}

function paint(s) {
  const canvas=by("thermal"),ctx=canvas.getContext("2d");
  const a=record.frames[index],w=canvas.width,h=canvas.height,sx=w/W,sy=h/H;
  const low=document.createElement("canvas");low.width=W;low.height=H;
  const c=low.getContext("2d"),im=c.createImageData(W,H);
  a.forEach((t,i)=>{
    const p=Math.max(0,Math.min(7.999999,(t-record.lo)/(record.hi-record.lo)*8));
    const k=Math.floor(p);
    for(let j=0;j<3;j++)im.data[4*i+j]=palette[k][j]+(palette[k+1][j]-palette[k][j])*(p-k);
    im.data[4*i+3]=255;
  });
  c.putImageData(im,0,0);
  ctx.imageSmoothingEnabled=!pixels;
  ctx.imageSmoothingQuality="low";
  ctx.drawImage(low,0,0,w,h);
  if(!pixels) contours(ctx,a,sx,sy,s.peak);
  if(pixels) {
    ctx.strokeStyle="#16142d44";ctx.lineWidth=1;ctx.beginPath();
    for(let j=sx;j<w;j+=sx){ctx.moveTo(j,0);ctx.lineTo(j,h);}
    for(let j=sy;j<h;j+=sy){ctx.moveTo(0,j);ctx.lineTo(w,j);}
    ctx.stroke();
  }
  const x=(s.x+.5)*sx,y=(s.y+.5)*sy;
  ctx.save();ctx.translate(x,y);
  ctx.beginPath();ctx.arc(0,0,13,0,2*Math.PI);
  for(let i=0;i<4;i++){ctx.moveTo(7,0);ctx.lineTo(24,0);ctx.rotate(Math.PI/2);}
  ctx.strokeStyle="#080e20dd";ctx.lineWidth=6;ctx.stroke();
  ctx.strokeStyle="white";ctx.lineWidth=2;ctx.stroke();ctx.restore();
  if(point){
    const [px,py]=point;
    ctx.strokeStyle="#67ffed";ctx.lineWidth=3;ctx.strokeRect(px*sx,py*sy,sx,sy);
    by("sample").textContent="["+px+", "+py+"]  "+unit(a[py*W+px]);
  }else by("sample").textContent="Выбери точку на карте";
}

function chart() {
  if(!record)return;
  const cv=by("chart"),c=cv.getContext("2d"),dpr=window.devicePixelRatio||1;
  const w=cv.clientWidth,h=cv.clientHeight,pad=34,end=w-11,b=h-21;
  cv.width=Math.round(w*dpr);cv.height=Math.round(h*dpr);c.scale(dpr,dpr);
  const stats=record.stats,last=stats.length-1;
  const lo=Math.floor((Math.min(limit,...stats.map(s=>s.peak))-2)/5)*5;
  const hi=Math.ceil((Math.max(limit,...stats.map(s=>s.pred??s.peak),...stats.map(s=>s.peak))+2)/5)*5;
  const X=i=>pad+i*(end-pad)/Math.max(1,last);
  const Y=x=>b-(x-lo)*(b-9)/(hi-lo);
  function line(x,y,u,v,color,dash=[],lw=1){
    c.beginPath();c.moveTo(x,y);c.lineTo(u,v);c.strokeStyle=color;
    c.lineWidth=lw;c.setLineDash(dash);c.stroke();c.setLineDash([]);
  }
  c.fillStyle="#a5b3c7";c.font="11px monospace";c.textAlign="right";
  for(let i=0;i<4;i++){
    const v=Math.round(lo+(hi-lo)*i/3);
    line(pad,Y(v),end,Y(v),"#2a3646");c.fillText(v+"°",pad-6,Y(v)+3);
  }
  c.textAlign="center";
  for(const n of new Set([0,Math.round(last*.25),Math.round(last*.5),Math.round(last*.75),last]))
    c.fillText(n,X(n),h-4);
  line(pad,Y(limit),end,Y(limit),"#b3c0d1",[4,5],1.2);
  c.fillStyle="#0b111962";c.fillRect(X(index),5,end-X(index),b-5);
  line(X(index),5,X(index),b,"#e0ecff99",[2,3]);
  for(const [k,color] of [["pred","#ff995f"],["peak","#57e0d3"]]){
    c.beginPath();c.strokeStyle=color;c.lineWidth=2;c.lineJoin="round";
    for(const s of stats)if(s[k]!==null)c.lineTo(X(s.i),Y(s[k]));
    c.stroke();
    const v=stats[index][k];
    if(v!==null){
      c.fillStyle=color;c.strokeStyle="#141c27";c.lineWidth=1.5;
      c.beginPath();c.arc(X(index),Y(v),3.7,0,Math.PI*2);c.fill();c.stroke();
    }
  }
}

function show(i) {
  if(!record)return;
  index=Math.min(record.frames.length-1,Math.max(0,i));
  const s=record.stats[index],[label,color]=status(s);
  by("state").textContent=label;by("state").style.color=color;
  by("now").innerHTML=fmt(s.peak)+"<small> °C</small>";
  by("future").innerHTML=s.pred===null?"—":fmt(s.pred,2)+"<small> °C</small>";
  by("futureLabel").textContent=record.ref?"Пик за следующие 100 мс":"Прогноз отключён";
  by("where").textContent="Пик  X "+s.x+"  ·  Y "+s.y;
  by("counter").textContent="Кадр "+index+" / "+(record.frames.length-1);
  by("tag").textContent=record.ref?record.key.replace("/","  /  "):"CSV  /  32 × 24";
  by("time").textContent=fmt(record.times[index],3)+" с";
  by("frame").value=index;by("limit").textContent=limit;
  if(!record.ref) by("truth").textContent="Проверяй порог по характеристикам своей платы.";
  else if(index+6>=record.ref.length) by("truth").textContent="Для проверки не хватает будущих кадров.";
  else if(s.pred===null) by("truth").textContent="Прогноз появится после первых семи замеров.";
  else {
    const actual=Math.max(...record.ref.slice(index+1,index+7));
    by("truth").innerHTML="Факт за 100 мс <b>"+unit(actual)+"</b> · ошибка <b>"+unit(Math.abs(actual-s.pred))+"</b>";
  }
  paint(s);chart();
}
function pause() {
  clearInterval(timer);timer=null;
  by("glyph").setAttribute("d","M6 4L20 12L6 20Z");by("play").setAttribute("aria-label","Воспроизвести");
}
function play() {
  if(!record)return;
  if(timer){pause();return;}
  if(index===record.frames.length-1)show(0);
  by("glyph").setAttribute("d","M5 4H10V20H5ZM14 4H19V20H14Z");by("play").setAttribute("aria-label","Пауза");
  timer=setInterval(()=>{show(index+1);if(index>=record.frames.length-1)pause();},1000/+by("speed").value);
}
function pick(e) {
  if(!record)return;
  const box=by("thermal").getBoundingClientRect();
  point=[Math.min(W-1,Math.max(0,Math.floor((e.clientX-box.left)*W/box.width))),
         Math.min(H-1,Math.max(0,Math.floor((e.clientY-box.top)*H/box.height)))];
  paint(record.stats[index]);
}
by("thermal").addEventListener("pointermove",pick);
by("thermal").addEventListener("click",pick);
by("chart").addEventListener("pointerdown",e=>{
  if(!record)return;
  pause();const r=by("chart").getBoundingClientRect();
  show(Math.round((e.clientX-r.left-34)/(r.width-45)*(record.frames.length-1)));
});
function mode(on) {
  pixels=on;by("pixel").setAttribute("aria-pressed",on);
  by("smooth").setAttribute("aria-pressed",!on);show(index);
}
by("pixel").onclick=()=>mode(true);by("smooth").onclick=()=>mode(false);
by("play").onclick=play;
by("prev").onclick=()=>{pause();show(index-1);};
by("next").onclick=()=>{pause();show(index+1);};
by("frame").oninput=e=>{pause();show(+e.target.value);};
by("speed").onchange=()=>{if(timer){pause();play();}};
by("threshold").oninput=e=>{limit=Number(e.target.value);show(index);};
by("info").onclick=by("explain").onclick=()=>{pause();by("manual").showModal();};
by("close").onclick=()=>by("manual").close();
by("example").onclick=()=>{limit=90;by("manual").close();choose("i7/encode-flac",47);};
by("mistake").onclick=()=>{limit=90;by("manual").close();choose("i7/t-test1",10);};
by("load").onclick=()=>{pause();by("file").click();};
by("file").onchange=async e=>{
  const f=e.target.files[0];if(!f)return;
  try {
    if(f.size>20000000)throw Error("Файл превышает 20 МБ.");
    const lines=(await f.text()).trim().split(/\r?\n/);
    const header=["time_s",...Array.from({length:N},(_,i)=>"p"+i)].join(",");
    if(lines.shift()!==header||!lines.length||lines.length>2000)
      throw Error("Ожидается CSV с полями time_s,p0,…,p767 и 1–2 000 кадрами.");
    const frames=[], times=[];
    for(const line of lines) {
      const a=line.split(",").map(v=>v.trim()?Number(v):NaN);
      const t=a.shift();
      if(a.length!==N||!Number.isFinite(t)||t<=times.at(-1)||a.some(v=>!Number.isFinite(v)||v < -100||v>500))
        throw Error("Ошибка времени или температуры в строке "+(times.length+2)+".");
      frames.push(a);times.push(t);
    }
    custom={frames,times};
    if(!by("work").querySelector('[value="custom"]'))by("work").add(new Option("Мои измерения · CSV","custom"));
    await select("custom",0);
  }catch(ex){error(ex.message);}
  e.target.value="";
};
by("export").onclick=()=>{
  if(!record)return;
  const lines=["time_s,frame,x,y,peak_c,forecast_c,limit_c,status"];
  record.stats.forEach(s=>lines.push([record.times[s.i].toFixed(8),s.i,s.x,s.y,s.peak,s.pred?.toFixed(4)??"",limit,status(s)[2]].join(",")));
  const link=document.createElement("a");
  link.href=URL.createObjectURL(new Blob([lines.join("\n")],{type:"text/csv"}));
  link.download="ThermoTrace-"+record.key.replace("/","-")+".csv";
  link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
for(const key of Object.keys(bundle.records)){
  by("work").add(new Option(key.replace("i7/","i7-8650U  ·  ").replace("i5/","i5-3337U  ·  "),key));
}
function choose(key,at){
  return select(key,at).catch(()=>error("Не удалось открыть запись. Используй актуальный Chrome, Firefox или Safari."));
}
by("work").onchange=e=>choose(e.target.value);
window.addEventListener("resize",chart);
choose("i7/encode-flac",47);
