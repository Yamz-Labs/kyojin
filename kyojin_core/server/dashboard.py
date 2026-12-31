# SPDX-License-Identifier: MIT
"""Built-in zero-dependency live telemetry cockpit served at GET /ui (and GET /)."""
from __future__ import annotations

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kyojin V2 — Live Engine Cockpit</title>
<style>
:root{--bg:#070a0f;--panel:#0e141f;--panel2:#131b29;--border:#1e2a3d;--text:#e6edf7;--muted:#7d8fa8;--accent:#22d3ee;--green:#34d399;--amber:#fbbf24;--red:#f87171;--mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;--sans:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:var(--sans);padding:20px;line-height:1.4}
.wrap{max-width:1280px;margin:0 auto;display:grid;gap:16px}
.top{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:14px 18px}
.brand{display:flex;align-items:center;gap:12px}
.dot{width:10px;height:10px;border-radius:50%;background:var(--green);box-shadow:0 0 10px var(--green)}
.dot.err{background:var(--red);box-shadow:0 0 10px var(--red)}
.title{font-weight:700;font-size:17px;letter-spacing:.3px}
.model{font-family:var(--mono);font-size:13px;color:var(--accent);background:rgba(34,211,238,.09);padding:3px 9px;border-radius:6px;border:1px solid rgba(34,211,238,.25)}
.pills{display:flex;flex-wrap:wrap;gap:8px;font-family:var(--mono);font-size:12px}
.pill{padding:4px 9px;border-radius:6px;background:var(--panel2);border:1px solid var(--border);color:var(--muted)}
.pill b{color:var(--text)}
.grid4{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px}
.label{font-size:11px;text-transform:uppercase;letter-spacing:.9px;color:var(--muted);margin-bottom:8px;display:flex;justify-content:space-between}
.val{font-family:var(--mono);font-size:30px;font-weight:700;font-variant-numeric:tabular-nums}
.unit{font-size:13px;color:var(--muted);font-weight:400;margin-left:4px}
.sub{font-family:var(--mono);font-size:12px;color:var(--muted);margin-top:8px;display:flex;justify-content:space-between;gap:8px}
.bar{height:6px;background:#182233;border-radius:99px;overflow:hidden;margin-top:10px}
.fill{height:100%;background:linear-gradient(90deg,var(--accent),var(--green));width:0%;transition:width .35s ease}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px}
canvas{width:100%;height:150px;display:block;margin-top:6px}
table{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:12px;margin-top:6px}
th{text-align:left;color:var(--muted);font-weight:500;padding:8px 10px;border-bottom:1px solid var(--border);font-size:11px;text-transform:uppercase}
td{padding:8px 10px;border-bottom:1px solid rgba(30,42,61,.55);font-variant-numeric:tabular-nums}
.ok{color:var(--green)}.warn{color:var(--amber)}.cyan{color:var(--accent)}
#chatLog{max-height:420px;overflow-y:auto;display:flex;flex-direction:column;gap:8px}
#chatLog:not(:empty){margin-bottom:10px}
.msg{white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px;padding:8px 11px;border-radius:8px;background:var(--panel2);border:1px solid var(--border)}
.msg.user{align-self:flex-end;max-width:85%;border-color:rgba(34,211,238,.35)}
.msg details{color:var(--muted);font-size:12px;margin-bottom:6px}
.msg summary{cursor:pointer}
.msg .err{color:var(--red)}
#chatForm{display:flex;gap:8px;align-items:flex-end}
#chatInput{flex:1;min-width:0;resize:vertical;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:9px 11px;font:14px var(--sans)}
button{background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:9px 14px;font:600 13px var(--sans);cursor:pointer}
button:disabled{opacity:.4;cursor:default}
.foot{font-family:var(--mono);font-size:11px;color:var(--muted);display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div class="brand">
      <span id="dot" class="dot"></span>
      <span class="title">KYOJIN V2</span>
      <span id="model" class="model">loading...</span>
    </div>
    <div class="pills">
      <span class="pill">backend <b id="backend">—</b></span>
      <span class="pill">family <b id="family">—</b></span>
      <span class="pill">ctx <b id="ctx">—</b></span>
      <span class="pill">spec <b id="specBadge">—</b></span>
      <span class="pill">vision <b id="visBadge">—</b></span>
      <span class="pill">uptime <b id="uptime">—</b></span>
    </div>
  </div>

  <div class="grid4">
    <div class="card">
      <div class="label"><span>Decode Speed</span><span class="ok" id="activeBadge">0 active</span></div>
      <div class="val"><span id="decTps">0.0</span><span class="unit">tok/s</span></div>
      <div class="sub"><span>output <b id="outTok">0</b></span><span>reqs <b id="reqCnt">0</b></span></div>
    </div>
    <div class="card">
      <div class="label"><span>Prefill &amp; Prefix Cache</span><span class="cyan" id="cacheHit">—</span></div>
      <div class="val"><span id="pfTps">0</span><span class="unit">tok/s</span></div>
      <div class="sub"><span>prompt <b id="inTok">0</b></span><span>cached <b id="cachedTok">0</b></span></div>
    </div>
    <div class="card">
      <div class="label"><span>Speculation (MTP / Draft)</span><span class="warn" id="accRate">—</span></div>
      <div class="val"><span id="tauVal">—</span><span class="unit">tok/rd</span></div>
      <div class="sub"><span>accepted <b id="specAcc">0</b></span><span>rounds <b id="specRds">0</b></span></div>
    </div>
    <div class="card">
      <div class="label"><span>Unified / GPU Memory</span><span id="memPct">—</span></div>
      <div class="val"><span id="memUsed">—</span><span class="unit">GiB</span></div>
      <div class="bar"><div id="memBar" class="fill"></div></div>
      <div class="sub"><span id="kvInfo">kv cache —</span><span id="slotsInfo">slots —</span></div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="label"><span>Live Decode Throughput (tok/s)</span><span id="peakTps" class="cyan">peak —</span></div>
      <canvas id="cDec"></canvas>
    </div>
    <div class="card">
      <div class="label"><span>Speculation Mean Accepted / Round (tau)</span><span id="specEff" class="warn">—</span></div>
      <canvas id="cTau"></canvas>
    </div>
  </div>

  <div class="card">
    <div class="label"><span>Engine &amp; Multi-User Telemetry</span><span id="sha" class="cyan">—</span></div>
    <table>
      <thead><tr><th>Metric</th><th>Value</th><th>Metric</th><th>Value</th></tr></thead>
      <tbody id="kvTable"><tr><td colspan="4" style="color:var(--muted)">Waiting for telemetry...</td></tr></tbody>
    </table>
  </div>

  <div class="card">
    <div class="label"><span>Chat</span><span id="chatState"></span></div>
    <div id="chatLog"></div>
    <form id="chatForm">
      <textarea id="chatInput" rows="2" placeholder="Message (Enter to send, Shift+Enter for a new line)" aria-label="Message"></textarea>
      <button id="chatSend" type="submit">Send</button>
      <button id="chatStop" type="button" disabled>Stop</button>
      <button id="chatNew" type="button">New chat</button>
    </form>
  </div>

  <div class="foot">
    <span>Kyojin V2 — One native engine for Apple Silicon (MLX), NVIDIA (CUDA), AMD Strix Halo (ROCm)</span>
    <span id="pollInfo">polling /health + /v1/stats (500ms)</span>
  </div>
</div>
<script>
const $=id=>document.getElementById(id);
const decHist=[], tauHist=[];
const MAX_PTS=90;
let prevOut=null, prevTs=null, prevAcc=null, prevRds=null, peakDec=0;

function fmtNum(n){
  if(n==null||isNaN(n))return'—';
  if(n>=1e6)return(n/1e6).toFixed(2)+'M';
  if(n>=1e3)return(n/1e3).toFixed(1)+'K';
  return String(Math.round(n));
}
function fmtUp(s){
  if(!s||s<0)return'—';
  const h=Math.floor(s/3600), m=Math.floor((s%3600)/60), sec=Math.floor(s%60);
  return h?`${h}h ${m}m`:m?`${m}m ${sec}s`:`${sec}s`;
}
function drawChart(canvasId, data, color, minY=0){
  const c=$(canvasId), dpr=window.devicePixelRatio||1;
  const w=c.clientWidth||400, h=c.clientHeight||150;
  if(c.width!==w*dpr||c.height!==h*dpr){c.width=w*dpr;c.height=h*dpr;}
  const g=c.getContext('2d');
  g.setTransform(dpr,0,0,dpr,0,0);
  g.clearRect(0,0,w,h);
  g.strokeStyle='#182233'; g.lineWidth=1;
  for(let i=1;i<=3;i++){const y=(h/4)*i;g.beginPath();g.moveTo(0,y);g.lineTo(w,y);g.stroke();}
  if(data.length<2)return;
  const maxY=Math.max(minY+1, ...data)*1.12;
  g.strokeStyle=color; g.lineWidth=2; g.beginPath();
  data.forEach((v,i)=>{
    const x=(i/(MAX_PTS-1))*w;
    const y=h-((v-minY)/(maxY-minY))*(h-14)-6;
    if(i===0)g.moveTo(x,y); else g.lineTo(x,y);
  });
  g.stroke();
  g.lineTo(((data.length-1)/(MAX_PTS-1))*w,h); g.lineTo(0,h); g.closePath();
  g.fillStyle=color+'1f'; g.fill();
}

async function poll(){
  try{
    const [hr, sr] = await Promise.all([fetch('/health'), fetch('/v1/stats')]);
    const h = await hr.json(), s = await sr.json();
    $('dot').className='dot';
    $('model').textContent=h.model||'unknown';
    $('backend').textContent=h.device||h.backend||(h.native?'native':'—');
    $('family').textContent=h.family||'—';
    $('ctx').textContent=h.ctx?fmtNum(h.ctx):'—';
    $('visBadge').textContent=h.vision?'ON':'OFF';
    $('sha').textContent=h.engine||h.sha||'kyojin_core';
    $('uptime').textContent=fmtUp(s.uptime_s||h.uptime_s);

    const outTok=s.completion_tokens||s.generated_tokens||0;
    const inTok=s.prompt_tokens||0;
    const cachedTok=s.cached_tokens||s.prefix_cache_hits_tokens||0;
    const now=performance.now()/1000;
    let liveDec=s.decode_tok_s||s.live_decode_tok_s||0;
    if(!liveDec && prevOut!==null && now>prevTs){
      liveDec=Math.max(0,(outTok-prevOut)/(now-prevTs));
    }
    prevOut=outTok; prevTs=now;
    if(liveDec>peakDec)peakDec=liveDec;

    $('decTps').textContent=liveDec.toFixed(1);
    $('peakTps').textContent='peak '+peakDec.toFixed(1)+' tok/s';
    $('outTok').textContent=fmtNum(outTok);
    $('reqCnt').textContent=fmtNum(s.requests||s.requests_total||0);
    const active=s.active_requests||h.active_requests||0;
    $('activeBadge').textContent=active+' active';

    const pfTps=s.prefill_tok_s||((s.prefill_ms>0&&inTok>0)?(inTok/(s.prefill_ms/1000)):0);
    $('pfTps').textContent=pfTps?Math.round(pfTps).toLocaleString():'—';
    $('inTok').textContent=fmtNum(inTok);
    $('cachedTok').textContent=fmtNum(cachedTok);
    $('cacheHit').textContent=inTok>0?((cachedTok/inTok)*100).toFixed(0)+'% reuse':'—';

    const rds=s.spec_rounds||0, acc=s.spec_accepted||0, drf=s.spec_drafted||0;
    const tau=rds>0?((acc+rds)/rds):null;
    const accPct=drf>0?((acc/drf)*100):null;
    $('specBadge').textContent=h.drafter_error?'ERR':(rds>0||h.spec_enabled!==false?'ON':'OFF');
    $('tauVal').textContent=tau?tau.toFixed(2):'—';
    $('accRate').textContent=accPct!==null?accPct.toFixed(1)+'% accept':'—';
    $('specAcc').textContent=fmtNum(acc);
    $('specRds').textContent=fmtNum(rds);
    $('specEff').textContent=tau?`mean ${tau.toFixed(2)} tok/round`:'idle';

    const memG=h.active_gb||h.memory_gb||s.memory_gb||null;
    const totG=h.total_memory_gb||h.vram_gb||null;
    $('memUsed').textContent=memG!==null?Number(memG).toFixed(1):'—';
    if(memG!==null&&totG){
      const pct=Math.min(100,(memG/totG)*100);
      $('memPct').textContent=pct.toFixed(0)+'% of '+Math.round(totG)+'G';
      $('memBar').style.width=pct+'%';
    }
    $('kvInfo').textContent='kv '+(h.kv_format||h.kv_mode||h.kv_bits||'auto');
    $('slotsInfo').textContent='slots '+(h.slots||h.max_slots||1);

    decHist.push(liveDec); if(decHist.length>MAX_PTS)decHist.shift();
    tauHist.push(tau||0); if(tauHist.length>MAX_PTS)tauHist.shift();
    drawChart('cDec',decHist,'#22d3ee',0);
    drawChart('cTau',tauHist,'#fbbf24',0);

    const rows=[
      ['Graph captures / fallbacks', `${h.graph_capture_warmups??'—'} / ${h.graph_capture_fallbacks??0}`, 'Spec drafted / accepted', `${fmtNum(drf)} / ${fmtNum(acc)}`],
      ['Spec rewinds', fmtNum(s.spec_rewinds||0), 'Prefix cache entries', fmtNum(s.prefix_cache_entries??h.prefix_cache_entries??0)],
      ['Native-only mode', String(Boolean(h.native)), 'Drafter status', h.drafter_error||'OK'],
    ];
    $('kvTable').innerHTML=rows.map(r=>`<tr><td>${r[0]}</td><td class="cyan">${r[1]}</td><td>${r[2]}</td><td class="ok">${r[3]}</td></tr>`).join('');
  }catch(e){
    $('dot').className='dot err';
    $('pollInfo').textContent='reconnecting...';
  }
}
poll();
setInterval(poll, 500);
</script>
<script>
// Chat box over /v1/chat/completions. Model text goes to the page through textContent only.
(()=>{
const el=id=>document.getElementById(id);
const log=el('chatLog'), input=el('chatInput'), send=el('chatSend'), stop=el('chatStop');
let history=[], abort=null;

function add(parent, tag, cls, text){
  const n=document.createElement(tag);
  if(cls)n.className=cls;
  if(text)n.textContent=text;
  parent.appendChild(n);
  return n;
}
function busy(on){
  send.disabled=on; stop.disabled=!on;
  el('chatState').textContent=on?'replying...':'';
}

async function ask(text){
  const turns=history;
  turns.push({role:'user',content:text});
  add(log,'div','msg user',text);
  const box=add(log,'div','msg');
  let think=null, out=null, reply='';
  const show=delta=>{
    const down=log.scrollHeight-log.scrollTop-log.clientHeight<40;
    if(delta.reasoning_content){
      if(!think){const d=add(box,'details');add(d,'summary','','thinking');think=add(d,'div');}
      think.textContent+=delta.reasoning_content;
    }
    if(delta.content){
      if(!out)out=add(box,'div');
      reply+=delta.content;
      out.textContent=reply;
    }
    if(down)log.scrollTop=log.scrollHeight;
  };
  const ctl=abort=new AbortController();
  busy(true);
  try{
    const r=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({messages:turns,stream:true}),signal:ctl.signal});
    if(!r.ok){
      const e=await r.json().catch(()=>({}));
      throw new Error((e.error&&e.error.message)||('HTTP '+r.status));
    }
    const reader=r.body.getReader(), dec=new TextDecoder();
    let buf='';
    for(;;){
      const {done,value}=await reader.read();
      if(done)break;
      buf+=dec.decode(value,{stream:true});
      const lines=buf.split('\\n');
      buf=lines.pop();
      for(const line of lines){
        if(!line.startsWith('data: ')||line==='data: [DONE]')continue;
        const ev=JSON.parse(line.slice(6));
        if(ev.error)throw new Error(ev.error.message||String(ev.error));
        const c=ev.choices&&ev.choices[0];
        if(c&&c.delta)show(c.delta);
      }
    }
  }catch(e){
    add(box,'div','err',e.name==='AbortError'?'stopped':e.message);
  }
  // a turn with no answer leaves the history, so the next request stays user / assistant in turn
  if(reply)turns.push({role:'assistant',content:reply}); else turns.pop();
  if(abort===ctl){abort=null;busy(false);}
}

el('chatForm').addEventListener('submit',e=>{
  e.preventDefault();
  const text=input.value.trim();
  if(!text||abort)return;
  input.value='';
  ask(text);
});
input.addEventListener('keydown',e=>{
  if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();el('chatForm').requestSubmit();}
});
stop.addEventListener('click',()=>{if(abort)abort.abort();});
el('chatNew').addEventListener('click',()=>{
  if(abort){abort.abort();abort=null;busy(false);}
  history=[];
  log.textContent='';
});
})();
</script>
</body>
</html>
""".encode("utf-8")
