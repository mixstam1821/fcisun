"""The map viewer: one static page (Leaflet) that reads ``latest.json``."""

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>fcisun: solar radiation, next 3 hours</title>
<link rel="icon" href="data:,">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
:root{--ink:#22262b;--soft:#5b636d;--line:#d9dde2;--sun:#c2570c}
*{box-sizing:border-box}
body{margin:0;height:100vh;display:grid;grid-template-columns:1fr 340px;font:14px/1.45 system-ui,sans-serif;color:var(--ink)}
#left{position:relative;min-width:0;display:grid;grid-template-rows:1fr auto}
#map{min-height:0}
#bar{padding:12px 16px;border-top:1px solid var(--line);background:#fff}
#bar output{font-weight:650;font-size:17px;font-variant-numeric:tabular-nums}
#row{display:flex;gap:12px;align-items:center;margin-top:6px}
#row input{flex:1;accent-color:var(--sun)}
button{font:inherit;padding:4px 12px;border:1px solid var(--line);background:#fff;border-radius:4px;cursor:pointer;min-width:64px}
#ticks{display:flex;justify-content:space-between;color:var(--soft);font-size:12px;margin-left:76px}
aside{border-left:1px solid var(--line);overflow:auto;padding:16px;background:#fff}
h1{font-size:18px;margin:0 0 2px}p{margin:0 0 12px;color:var(--soft)}
#stale{display:none;background:#fdecea;color:#8c1d18;padding:8px 10px;border-radius:4px;margin-bottom:12px}
#scale{height:10px;border-radius:2px;background:linear-gradient(90deg,#000004,#420a68,#932667,#dd513a,#fca50a,#fcffa4)}
.lab{display:flex;justify-content:space-between;color:var(--soft);font-size:12px;margin-bottom:18px}
.plant{border-top:1px solid var(--line);padding:12px 0}.plant b{display:block}
.plant .x{float:right;min-width:0;padding:0 8px;color:var(--soft)}
#map{cursor:crosshair}
.risk{color:#b3261e;font-weight:600}.num{font-variant-numeric:tabular-nums}
.plant svg{width:100%;height:auto;display:block;margin-top:6px}
@media(max-width:760px){body{grid-template-columns:1fr;grid-template-rows:62vh auto;height:auto}aside{border-left:0;border-top:1px solid var(--line)}}
</style></head><body>
<div id="left"><div id="map"></div>
<div id="bar"><output id="when">loading</output>
<div id="row"><button id="play">Play</button><input id="t" type="range" min="0" max="0" value="0" aria-label="lead time"></div><div id="ticks"></div></div></div>
<aside><div id="stale" role="status"></div><h1>Solar radiation, next 3 hours</h1><p id="meta"></p>
<div id="scale"></div><div class="lab"><span>0</span><span>500</span><span>1000 W/m²</span></div><div id="places"></div><div id="plants"></div>
<p style="margin-top:16px">Line: expected value. Band: P10 to P90. Dashed: cloud-free sky. Values over the sea are not checked.</p><p>Research use only. Data © EUMETSAT / LSA SAF. Times in UTC.</p></aside>
<script>
const map=L.map('map',{zoomSnap:.25}).setView([38.3,24],6);      // until the first forecast sets the area
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:12,attribution:'© OpenStreetMap contributors'}).addTo(map);
map.createPane('sun').style.zIndex=350;
const $=id=>document.getElementById(id),pins=L.layerGroup().addTo(map);
let d=null,layer=null,timer=null,fitted=false;
const hm=s=>s.slice(11,16);
function show(k){if(!d)return;const f=d.frames[k];$('t').value=k;
  $('when').textContent=hm(f.time)+(f.lead?`  (+${f.lead} min, forecast)`:'  (now, from the image)');
  const n=L.imageOverlay(f.png,d.bounds,{pane:'sun'}).addTo(map);if(layer)map.removeLayer(layer);layer=n;}
// F: [{lead, v:[low, mean, high], clear}], top: end of the scale, unit: text
function chart(F,top,unit){const W=300,H=110,l=34,b=18,last=F.at(-1).lead||1,X=m=>l+(W-l-6)*m/last,Y=v=>(H-b)-(H-b-6)*Math.min(v,top)/top;
  const pt=g=>F.map(f=>X(f.lead).toFixed(1)+','+Y(g(f)).toFixed(1)),band=pt(f=>f.v[2]).concat(pt(f=>f.v[0]).reverse()).join(' ');
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="forecast"><line x1="${l}" x2="${W}" y1="${Y(0)}" y2="${Y(0)}" stroke="#d9dde2"/>
  <text x="0" y="${Y(top)+8}" font-size="10" fill="#5b636d">${top}</text><text x="0" y="${Y(0)}" font-size="10" fill="#5b636d">0 ${unit}</text>
  <polygon points="${band}" fill="#fca50a" opacity=".35"/><polyline points="${pt(f=>f.clear)}" fill="none" stroke="#8a929c" stroke-dasharray="3 3"/>
  <polyline points="${pt(f=>f.v[1])}" fill="none" stroke="#c2570c" stroke-width="2"/>
  ${[0,60,120,180].filter(m=>m<=last).map(m=>`<text x="${X(m)}" y="${H-4}" font-size="10" fill="#5b636d" text-anchor="${m?(m==last?'end':'middle'):'start'}">${m?'+'+m:'now'}</text>`).join('')}</svg>`;}
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function side(){pins.clearLayers();
  $('meta').textContent=`From the scan that ended at ${d.issued_from.slice(0,10)} ${hm(d.issued_from)}, model: ${d.model}`;
  $('plants').innerHTML=d.plants.length?d.plants.map(p=>{L.circleMarker([p.lat,p.lon],{radius:7,color:p.state=='risk'?'#b3261e':'#fff',weight:2,fillColor:'#22262b',fillOpacity:1}).bindTooltip(esc(p.name)).addTo(pins);
    return `<div class="plant"><b>${esc(p.name)}</b><span class="num">now ${p.mw_now.toFixed(1)} of ${p.capacity_mw} MW</span>${p.state=='risk'?' <span class="risk">may fall fast</span>':''}${chart([{lead:0,v:[p.mw_now,p.mw_now,p.mw_now],clear:p.clear_now},...p.forecast.map(f=>({lead:f.lead,v:f.mw,clear:f.clear_mw}))],p.capacity_mw,'MW')}</div>`}).join('')
:'';}
// --- click on the map: the forecast at that point
let places=[],vals=null;const dots=L.layerGroup().addTo(map);
try{places=JSON.parse(localStorage.getItem('fcisun-places')||'[]')}catch(e){}
const name=p=>`${Math.abs(p.lat).toFixed(2)}° ${p.lat<0?'S':'N'}, ${Math.abs(p.lon).toFixed(2)}° ${p.lon<0?'W':'E'}`;
function at(p){const g=d.grid;if(!g||!vals)return null;const r=Math.floor((g.north-p.lat)/g.step),c=Math.floor((p.lon-g.west)/g.step);
  if(r<0||c<0||r>=g.rows||c>=g.cols)return null;const get=k=>{const v=vals[(k*g.rows+r)*g.cols+c];return v==255?null:v*5};
  const F=d.frames.map((f,i)=>({lead:f.lead,time:f.time,v:[get(4*i),get(4*i+1),get(4*i+2)],clear:get(4*i+3)})).filter(f=>f.v[1]!=null&&f.clear!=null);
  return F.length&&F[0].lead==0?F:null}
function drawPlaces(){dots.clearLayers();
  $('places').innerHTML=places.map((p,i)=>{L.circleMarker([p.lat,p.lon],{radius:6,color:'#fff',weight:2,fillColor:'#c2570c',fillOpacity:1}).bindTooltip(name(p)).addTo(dots);
    const F=d&&at(p),x=`<button class="x" data-i="${i}" aria-label="remove this place">×</button>`;
    if(!F)return `<div class="plant">${x}<b>${name(p)}</b>${d?'no forecast here (outside the area, or the sun is too low)':''}</div>`;
    const h=F.find(f=>f.lead==60);
    return `<div class="plant">${x}<b>${name(p)}</b><span class="num">now ${F[0].v[1]} W/m²${h?`, in 1 hour ${h.v[1]} (${h.v[0]} to ${h.v[2]})`:''}</span>${F.length>1?chart(F,1000,'W/m²'):''}</div>`}).join('')
    ||'<p>Click on the map to see the next 3 hours at any place.</p>';
  $('places').querySelectorAll('.x').forEach(b=>b.onclick=()=>{places.splice(+b.dataset.i,1);keep()});}
function keep(){try{localStorage.setItem('fcisun-places',JSON.stringify(places))}catch(e){}drawPlaces()}
map.on('click',e=>{const q=e.latlng.wrap();places=[{lat:+q.lat.toFixed(3),lon:+q.lng.toFixed(3)},...places].slice(0,5);keep()});
async function load(){try{const n=await(await fetch('latest.json?'+Date.now())).json();const fresh=!d||n.issued!=d.issued;d=n;
    if(fresh){$('t').max=d.frames.length-1;$('ticks').innerHTML=d.frames.map(f=>`<span>${f.lead?'+'+f.lead:'now'}</span>`).join('');
      if(!fitted){map.fitBounds(d.bounds);fitted=true}side();vals=null;try{if(d.grid)vals=new Uint8Array(await(await fetch(d.grid.file)).arrayBuffer())}catch(e){}drawPlaces();show(Math.min(+$('t').value,d.frames.length-1));}
    const age=(Date.now()-Date.parse(d.issued_from))/6e4;$('stale').style.display=age>d.stale_minutes?'block':'none';
    $('stale').textContent=`Old forecast: the last scan is ${age<120?Math.round(age)+' min':Math.round(age/60)+' h'} old. At night there are no new forecasts.`;
  }catch(e){$('when').textContent='No forecast yet. Forecasts need daylight, and the first one takes a few minutes.'}}
$('t').oninput=e=>show(+e.target.value);
$('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('play').textContent='Play';return}
  $('play').textContent='Pause';timer=setInterval(()=>d&&show((+$('t').value+1)%d.frames.length),900)};
drawPlaces();load();setInterval(load,60000);
</script></body></html>
"""
