<!doctype html>
<html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HybridRSI · 请求时间线</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f4f6;color:#1c3448;font:14px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{background:#102d40;color:white;padding:23px 5% 29px;border-bottom:4px solid #17a892}h1,h2,h3{margin:4px 0}h1{font-size:27px;line-height:1.45}h2{font-size:19px}
header small{color:#83e6d6;letter-spacing:2px;font:14px Consolas}main{margin:auto;padding:20px 3.5%;max-width:1550px}
section,.card{background:white;border:1px solid #dbe4e9;border-radius:12px;padding:19px;margin-bottom:15px;box-shadow:0 3px 11px #12374505;min-width:0}
.cards{display:grid;gap:12px;grid-template-columns:repeat(4,1fr)}.card{padding:13px 18px;font-size:13px;color:#476377}
strong{font-size:24px;display:block;color:#16364a}p{margin:7px 0 12px}.muted,small{color:#506d82;font-size:13px}
.bar,.legend{display:flex;flex-wrap:wrap;align-items:center;gap:8px 14px;margin:10px 0}.legend i{height:10px;width:11px;border-radius:2px;display:inline-block;margin-right:5px}
label{font-size:13px;color:#456076}button,select,a{font-size:13px;border:1px solid #cbd9e1;border-radius:6px;color:#183b53;padding:7px;background:white;max-width:100%;cursor:pointer}
button,a{background:#f2f9f8;text-decoration:none}button:hover,a:hover{background:#d7f2ec}button.on{background:#0d675e;color:white}
.scroll{overflow:auto;max-height:520px}table{border-collapse:collapse;white-space:nowrap;min-width:100%;font-size:13px}td,th{text-align:right;padding:6px 9px;border-bottom:1px solid #e8eff3}
th{position:sticky;top:0;z-index:2;background:#edf3f6;font-weight:500}th:first-child,td:first-child{text-align:left}
tr[data-id],tr[data-case]{cursor:pointer}tr:hover, tr.sel{background:#e1f4ee}tr.bad,.bad{background:#fff0eb;color:#ac3628}
.tag{color:#05675e;font-weight:600}svg{display:block;width:100%;min-width:790px}svg text{fill:#27485d;font:12px 'Segoe UI','Microsoft YaHei',sans-serif}
.notice{padding:10px 14px;background:#edf6fb;border-left:3px solid #3c7da6;font-size:13px}
summary{cursor:pointer;font-weight:600;margin:10px 0}#runbar{margin:0 0 16px}#trial{max-width:460px}
@media(max-width:760px){.cards{grid-template-columns:1fr 1fr}main{padding:12px}section{padding:11px}h1{font-size:21px}#trial{max-width:80vw}}
</style></head><body>
<header><small>HYBRIDRSI　/　INFERENCE LAB</small><h1 id="title"></h1><div>请求级回放　·　稳态对照　·　时间单位 ms　·　吞吐单位 token/s</div></header>
<main>
<div id="runbar" class="bar"></div><div class="cards" id="cards"></div>
<section><h2>各场景综合时间线</h2>
<p>只统计正式轮次。每次以整批提交为零点，按相同场景、方案和槽位对齐后计算算术平均。所有方案共用一条时间轴，红线表示平均首 token 时刻。</p>
<div class="bar"><label>场景　<select id="scene"></select></label><button id="before">上一场景</button><button id="after">下一场景</button><label>视图　<select id="view"><option value="all">每条请求</option><option value="batch">批内均值</option></select></label><a id="export">下载平均时间线 CSV</a></div>
<div class="legend" id="leg"></div><div id="plot" class="scroll" style="max-height:910px"></div><div id="means" class="scroll"></div>
<p id="insight" class="notice"></p>
<div id="sensitivity" hidden>
<h3>接受率变化对 TPOT 的影响</h3>
<div class="bar"><label>假设草稿接受率　<input id="alpha" type="range" min="0" max="100" value="80" step="1"> <output id="rate"></output></label></div>
<div id="forecast" class="scroll"></div>
<p>估算 TPOT = 实测 ITL ÷（1 + 草稿宽度 × 假设接受率）。假设每轮时长固定、输出足够长，忽略末包裁剪与批尾等待。实际负载会改变计算与通信时长，估算值仅用于分析敏感性。</p>
</div>
<details><summary>展开全部场景的方案对比时间线</summary><div class="scroll" id="atlas"></div></details>
</section>
<section><h2>正式测试矩阵</h2>
<div class="bar"><label>汇总　<select id="agg"><option value="">多轮平均</option><option value="median_">多轮中位数</option></select></label>
<label>筛选批量　<select id="bs"></select></label><label>对比指标　<select id="metric"></select></label><a id="mx">下载矩阵 CSV</a></div>
<div id="chart" class="scroll"></div><div id="matrix" class="scroll"></div>
<h3>解码轮耗时与投机接受率</h3>
<p>ITL 按首 token 后的解码总耗时除以活跃解码轮数，单位为 ms/轮。≈ 表示缺少轮数，按主机收到的包数估计。逐 token 交付间隔与逐包均摊间隔另列，前者对同包 token 记零，后者把包间等待均摊到实际输出。预热不参与汇总。</p>
<div id="itls" class="scroll"></div>
<p class="muted">点击任意行切换到对应综合时间线。延迟收益为基线减去候选后除以基线，红底表示输出或状态核验失败。P95 使用所有正式请求的最近秩。</p></section>
<section><h2>全程回放与逐批明细</h2><div id="duration"></div><div id="overview" class="scroll"></div>
<div id="filters" class="bar"></div><div class="bar"><button id="prev">←</button><select id="trial"></select><button id="next">→</button><button id="clear">清除筛选</button><button id="fail">下一处偏差</button><a id="rx">下载全部请求</a><span class="muted" id="count"></span></div>
<div id="batch"></div><div id="list" class="scroll"></div>
</section>
<section id="layout" hidden></section>
<section id="replay"></section>
<section><h2>计时范围与冷启动</h2><div class="scroll" id="setup"></div>
<p>TTFT 从批次提交到引擎读出各请求的首 token。批内 TPOT 为各请求首末 token 时间差之和除以首 token 之后提交的 token 总数。解码吞吐从最早首 token 到最晚末 token。端到端吞吐按整批输出数和实际调用时长计算，不计网络和外部排队。</p>
<p>预填吞吐只计未命中的 token。等待列包括校验及前序请求占用，预填后等待包括其余请求预填及解码初始化。分块和返回包时间均可在逐批明细中展开。原始批次、独立参考、预热、诊断及纯解码重放分开统计。</p></section>
</main>
<script type="application/json" id="raw">__DATA__</script>
<script>
"use strict";
const $=s=>document.getElementById(s), all=JSON.parse($("raw").textContent);
const second=!!all.extra&&location.hash==="#extra", data=second?all.extra:all;
const M=data.matrix,T=data.trials,pre=second?"extra-":"",arms=Array.from(new Set(M.map(r=>r.arm)));
const F=(v,n=2)=>v==null||!isFinite(v)?"—":Number(v).toFixed(n),pct=v=>F(100*v)+"%";
const esc=v=>String(v).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;").replaceAll("'","&#39;");
const mean=(r,k)=>r.reduce((s,t)=>s+t[k],0)/r.length;
const text={mixed:"混合",contiguous:"连续 KV",paged:"分页 KV",eager128:"原生 128",graph128:"图 128",graph64:"图 64",graph32:"图 32",direct128:"直写 128",reference:"独立参考",warmup:"预热",diagnostic:"诊断",measure:"正式",base:"原方案",tuned:"调优"};
function nameOf(x){return Object.hasOwn(text,x)?text[x]:x}
const label=n=>Number(n)>0&&Number(n)%1024===0?Number(n)/1024+"K":nameOf(n);
const id=t=>JSON.stringify([t.case,t.batch]), caption=t=>label(t.case)+"　B"+t.batch;
const scenes=M.filter((x,i)=>M.findIndex(y=>id(x)==id(y))==i);
const palette=["#628199","#007f74","#545fae","#ca7c23","#b95876","#235275"];
const colors=["#d5e0e8","#078779","#f4c578","#7665ac"];
function opts(el,values){el.replaceChildren(...values.map(([key,value])=>new Option(value,key)))}
function tab(head,body){return '<table><thead><tr>'+head.split("|").map(v=>'<th>'+esc(v)+'</th>').join("")+'</tr></thead><tbody>'+body.join("")+'</tbody></table>'}
function tr(items,attr=""){return '<tr '+attr+'>'+items.map(v=>'<td>'+esc(v)+'</td>').join("")+'</tr>'}
function svg(content,h){return '<svg viewBox="0 0 1130 '+h+'">'+content+'</svg>'}
function line(x,y,z){return '<path d="M'+x+' '+y+'V'+z+'" stroke="#d14041" stroke-width="2"/>'}
function rect(x,y,w,h,c,hint,attr=""){return '<rect x="'+x+'" y="'+y+'" width="'+Math.max(w,0)+'" height="'+h+'" fill="'+c+'" rx="1" '+attr+'><title>'+esc(hint)+'</title></rect>'}
function tx(x,y,s,anchor="start"){return '<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+esc(s)+'</text>'}
function strip(rows,packets=false){
 if(!rows.length)return "";
 const max=Math.max(...rows.map(r=>r.last_ms),.001),scale=866/max, X=v=>180+scale*v,H=36+rows.length*32;
 let code="";
 for(let j=0;j<=5;j++){const x=X(j*max/5);code+='<path d="M'+x+' 20V'+(H-7)+'" stroke="#dce5eb"/>'+tx(x,14,F(max*j/5,1),"middle")}
 rows.forEach((r,i)=>{
  const y=28+32*i;
  code+=tx(0,y+14,r.caption)+tx(1122,y+14,F(r.last_ms,1),"end");
  let p=0;
  for(let [j,key] of ["wait_ms","prefill_ms","join_ms","decode_ms"].entries()){
   const z=p+r[key];code+=rect(X(p),y,scale*r[key],20,colors[j],r.caption+" · "+["等待","预填","就绪后等待","解码"][j]+" "+F(r[key],3)+" ms");p=z
  }
  if(packets){let a=r.wait_ms;
   for(const [when,n] of r.chunks){code+=lineThin(X(when),y,"#edf3f6");a=when}
   a=r.ttft_ms;for(const [when,n] of r.packets){code+=rect(X(a),y,scale*(when-a),20,"#7665ac",F(when,4)+" ms · "+n+" token");code+=lineThin(X(when),y,"#e2ddff");a=when}
  }
  code+=line(X(r.ttft_ms),y-3,y+23)
 });
 return svg(code,H)
}
function lineThin(x,y,c){return '<path d="M'+x+' '+y+'v20" stroke="'+c+'" stroke-width=".8"/>'}
$("title").textContent=document.title=all.title;
$("runbar").innerHTML='<button id="home" class="'+(!second?'on':'')+'">主实验</button>'+(all.extra?'<button id="ex" class="'+(second?'on':'')+'">补充实验</button>':'')+'<span class="muted">当前基线　'+esc(nameOf(data.baseline))+'</span>';
$("home").onclick=()=>{location.hash="main";location.reload()};
if($("ex"))$("ex").onclick=()=>{location.hash="extra";location.reload()};
$("cards").innerHTML=[["正式场景",scenes.length],["方案组合",M.length],["全部请求 · 含预热",data.requests.toLocaleString()],["最低正式命中率",F(100*Math.min(...M.map(x=>x.min_hit)),3)+"%"]].map(([a,b])=>'<div class="card">'+esc(a)+'<strong>'+esc(b)+'</strong></div>').join("");
$("export").href=pre+"mean-timeline.csv";$("mx").href=pre+"matrix.csv";$("rx").href=pre+"requests.csv";
$("leg").innerHTML=["等待预填","自身预填","就绪后等待","解码","首 token"].map((a,i)=>'<span><i style="background:'+(colors[i]||"#d14041")+'"></i>'+a+'</span>').join("");
opts($("scene"),scenes.map((r,j)=>[j,caption(r)]));
$("scene").value=Math.max(0,scenes.findIndex(x=>x.case=="mixed"&&x.batch==8));
function merged(r){let a={caption:nameOf(r.arm)};for(let k of ["wait_ms","prefill_ms","join_ms","ttft_ms","decode_ms","last_ms"])a[k]=mean(r.slots,k);return a}
function scene(){
 let rows=M.filter(t=>id(t)==id(scenes[+$("scene").value]));
 let samples=rows.filter(t=>t.speculation_width&&t.packet_count&&!t.bad_batches);
 $("sensitivity").hidden=!samples.length;
 function forecast(){
  let alpha=+$("alpha").value/100;
  $("rate").textContent=pct(alpha);
  $("forecast").innerHTML=tab("方案|原始接受率|每包实际输出|实测 ITL ms/轮|实测 TPOT ms|假设每轮输出|估算 TPOT ms",samples.map(t=>{
    let tokens=1+t.speculation_width*alpha;
    return tr([nameOf(t.arm),pct(t.raw_acceptance),F(t.emitted_per_packet,3),F(t.itl_ms,3),F(t.itl_mean_ms,4),F(tokens,2),F(t.itl_ms/tokens,4)])
  }))
 }
 $("alpha").oninput=forecast;
 if(samples.length)forecast();
 let lines=rows.flatMap(t=>$("view").value=="all"?t.slots.map(r=>({...r,caption:nameOf(r.arm)+"　"+r.slot+" · "+label(r.length)})):[merged(t)]);
 $("plot").innerHTML=strip(lines);
 $("means").innerHTML=tab("方案|轮次|平均等待|自身预填|就绪后等待|首 token|末 token|TPOT|ITL ms/轮|端到端吞吐|错位 / 输出",rows.map(t=>{let r=merged(t);return tr([nameOf(t.arm),t.reps,F(r.wait_ms),F(r.prefill_ms),F(r.join_ms),F(r.ttft_ms),F(r.last_ms),F(t.tpot_ms,4),(t.itl_estimated?"≈":"")+F(t.itl_ms,4),F(t.e2e_tps),t.errors+" / "+t.tokens],t.bad_batches?'class="bad"':"")}));
 let best=rows.filter(t=>!t.bad_batches).sort((a,b)=>a.ttft_ms-b.ttft_ms)[0];
 let fast=rows.filter(t=>!t.bad_batches&&t.tpot_ms!=null).sort((a,b)=>a.tpot_ms-b.tpot_ms)[0];
 $("insight").textContent=best?caption(best)+"　正式轮次未报告偏差的方案中，"+(fast?nameOf(fast.arm)+" 的平均 TPOT 最低，为 "+F(fast.tpot_ms,4)+" ms。":"")+nameOf(best.arm)+" 的平均 TTFT 最低，为 "+F(best.ttft_ms)+" ms。请求自身预填之外的时间占 "+pct(1-merged(best).prefill_ms/best.ttft_ms)+"。":"当前场景的候选均有异常，需先核对原始结果。"
}
$("view").onchange=$("scene").onchange=scene;
for(let [k,v] of [["before",-1],["after",1]])$(k).onclick=()=>{$("scene").selectedIndex=($("scene").selectedIndex+v+scenes.length)%scenes.length;scene()};
$("atlas").innerHTML=scenes.map(s=>'<h3>'+esc(caption(s))+'</h3>'+strip(M.filter(t=>id(t)==id(s)).map(merged))).join("");scene();
const metrics={ttft_ms:"TTFT",tpot_ms:"TPOT",e2e_tps:"端到端吞吐",prefill_tps:"实际预填吞吐",decode_tps:"解码吞吐"};
opts($("metric"),Object.entries(metrics));
opts($("bs"),[["","全部"],...Array.from(new Set(M.map(t=>t.batch)),n=>[n,"B"+n])]);
function matrix(){
 const rows=M.filter(t=>!$("bs").value||+$("bs").value==t.batch), prefix=$("agg").value,col=prefix+$("metric").value, top=Math.max(...rows.map(t=>t[col]||0),.01);
 let content="";
 $("matrix").innerHTML=tab("场景|方案|最低命中|TTFT|降幅|TTFT P95|TPOT|降幅|预填吞吐|解码吞吐|端到端吞吐|错位 / 输出|异常批次",rows.map((t,i)=>{
  let y=23*i+2,w=(t[col]||0)*731/top,r=rows.find(r=>id(r)==id(t)&&r.arm==data.baseline);
  let attr='data-case="'+scenes.findIndex(s=>id(s)==id(t))+'"';
  content+=tx(0,y+13,caption(t)+" · "+nameOf(t.arm))+rect(190,y,w,16,t.bad_batches?"#bf5244":palette[arms.indexOf(t.arm)%palette.length],nameOf(t.arm)+" "+F(t[col],4),attr)+tx(205+w,y+13,F(t[col],3));
  return tr([caption(t),nameOf(t.arm),pct(t.min_hit),F(t[prefix+"ttft_ms"]),pct(1-t[prefix+"ttft_ms"]/r[prefix+"ttft_ms"]),F(t.p95_ms),F(t[prefix+"tpot_ms"],4),t.tpot_ms&&r.tpot_ms?pct(1-t[prefix+"tpot_ms"]/r[prefix+"tpot_ms"]):"—",F(t[prefix+"prefill_tps"]),F(t[prefix+"decode_tps"]),F(t[prefix+"e2e_tps"]),t.errors+" / "+t.tokens,t.bad_batches],attr+(t.bad_batches?' class="bad"':""))
 }));$("chart").innerHTML=svg(content,rows.length*23+4)
 $("itls").innerHTML=tab("场景|方案|轮数|ITL ms/轮|每轮输出|间隔数|逐 token 均值|P50|P95|P99|最大|零间隔|分摊 P95|包间隔 P95|每包输出|有效接受率|未裁剪接受率",rows.map(t=>tr([
    caption(t),nameOf(t.arm),t.decode_rounds,(t.itl_estimated?"≈":"")+F(t.itl_ms,4),F(t.tokens_per_round,3),t.itl_samples,F(t.itl_mean_ms,4),F(t.itl_p50_ms,3),F(t.itl_p95_ms,3),F(t.itl_p99_ms,3),F(t.itl_max_ms,3),
    t.zero_itl_fraction==null?"—":pct(t.zero_itl_fraction),F(t.amortized_itl_p95_ms,4),F(t.packet_gap_p95_ms,3),
    F(t.emitted_per_packet,3),t.acceptance==null?"—":pct(t.acceptance),t.raw_acceptance==null?"—":pct(t.raw_acceptance)
 ])))
}
$("metric").onchange=$("agg").onchange=$("bs").onchange=matrix;matrix();
$("chart").onclick=$("matrix").onclick=e=>{let row=e.target.closest("[data-case]");if(row){$("scene").value=row.dataset.case;scene();$("scene").scrollIntoView({block:"center"})}};
const fields=["phase","case","batch","arm","rep"],fl=[];
fields.forEach((k,i)=>{let v=document.createElement("select");opts(v,[["",["全部阶段","全部场景","全部批量","全部方案","全部轮次"][i]],...Array.from(new Set(T.map(t=>t[k])),a=>[a,k=="case"?label(a):nameOf(a)])]);v.onchange=filter;$("filters").append(v);fl.push(v)});
let shown=T,current=T.find(t=>t.phase=="measure")||T[0];
const failed=t=>t.bad_ranks||t.bad_states||t.errors||Object.keys(t.state_diff).length;
const desc=t=>"#"+t.serial+" · "+nameOf(t.phase)+" · "+caption(t)+" · "+nameOf(t.arm)+" · R"+t.rep;
function show(t){
 if(!t)return;current=t;$("trial").value=t.serial;
 $("batch").innerHTML='<h3>'+esc(desc(t))+'</h3><p class="'+(failed(t)?"bad":"muted")+'">提交于 '+F(t.begin/1000,4)+' s　耗时 '+F(t.elapsed_ms)+' ms　捕获 '+t.captured+' 张图　输出异常卡数 '+t.bad_ranks+'　状态异常卡数 '+t.bad_states+'　差异字段 '+esc(Object.keys(t.state_diff).join("、")||"—")+'</p><div class="scroll">'+strip(t.rows.map(r=>({...r,caption:"槽 "+r.slot+" · "+label(r.length)})),true)+'</div><div class="scroll">'+tab("槽位|模板|长度|命中|等待|自身预填|就绪后等待|首 token|末 token|TPOT|ITL ms/轮|逐 token P95|逐 token P99|分摊 P95|每包输出|接受率|输出|错位",t.rows.map(r=>tr([r.slot,r.sequence,r.length,r.hits,F(r.wait_ms),F(r.prefill_ms),F(r.join_ms),F(r.ttft_ms),F(r.last_ms),F(r.tokens>1?r.decode_ms/(r.tokens-1):null,4),(r.itl_estimated?"≈":"")+F(r.itl_ms,4),F(r.itl_p95_ms,3),F(r.itl_p99_ms,3),F(r.amortized_itl_p95_ms,4),F(r.emitted_per_packet,3),r.acceptance==null?'—':pct(r.acceptance),r.tokens,r.errors],r.errors?'class="bad"':'')))+'</div><details><summary>分块与解码包到达时刻</summary><div class="scroll">'+tab("槽位|事件|序号|距提交 ms|实际 token 数",t.rows.flatMap(r=>["chunks","packets"].flatMap(k=>r[k].map(([x,n],i)=>tr([r.slot,k=="chunks"?"预填块":"返回包",i+1,F(x,4),n])))))+'</div></details>';
 document.querySelectorAll("#list tr[data-id]").forEach(el=>el.classList.toggle("sel",+el.dataset.id==t.serial))
}
function filter(){
 shown=T.filter(t=>fields.every((k,i)=>!fl[i].value||String(t[k])==fl[i].value));opts($("trial"),shown.map(t=>[t.serial,desc(t)]));
 $("count").textContent=shown.length+" 批 / "+shown.reduce((s,t)=>s+t.batch,0)+" 条";
 $("list").innerHTML=tab("编号|阶段|场景|方案|轮次|起点 s|总耗时|TTFT|TPOT|吞吐|错位",shown.map(t=>tr([t.serial,nameOf(t.phase),caption(t),nameOf(t.arm),t.rep,F(t.begin/1000,3),F(t.elapsed_ms),F(t.ttft_ms),F(t.tpot_ms,4),F(t.e2e_tps),t.errors],'data-id="'+t.serial+'"'+(failed(t)?' class="bad"':''))));
 if(shown.length)show(shown.includes(current)?current:shown[0]);else $("batch").textContent="未找到对应批次"
}
function clear(t){for(let f of fl)f.value="";current=t;filter()}
$("prev").onclick=()=>show(shown[shown.indexOf(current)-1]);$("next").onclick=()=>show(shown[shown.indexOf(current)+1]);
$("clear").onclick=()=>clear(current);$("fail").onclick=()=>clear(T.find(t=>t.serial>current.serial&&failed(t))||T.find(failed)||current);
$("trial").onchange=()=>show(T.find(t=>t.serial==$("trial").value));$("list").onclick=e=>{let r=e.target.closest("[data-id]");if(r){show(T.find(t=>t.serial==r.dataset.id));$("filters").scrollIntoView()}};
const full=Math.max(...T.map(t=>t.end),...data.replay.map(x=>x.end))||1;
$("duration").textContent=T.length+" 个请求批次，覆盖 "+F(full/1000)+" s。绿色为正式请求，橙色为预热，灰蓝为参考或诊断，红色为异常。点击色块定位批次。";
$("overview").innerHTML=svg(T.map(t=>rect(1100*t.begin/full,4,Math.max(.65,1100*t.elapsed_ms/full),28,failed(t)?"#c23f36":t.phase=="measure"?"#178575":t.phase=="warmup"?"#dc9940":"#6d8397",desc(t),'data-id="'+t.serial+'"')).join("")+tx(0,52,"0 s")+tx(1100,52,F(full/1000)+" s","end"),58);
$("overview").onclick=e=>{if(e.target.dataset.id)clear(T.find(t=>t.serial==e.target.dataset.id))};filter();
$("setup").innerHTML=tab("记录|场景|模式|开始 ms|结束 ms|耗时 ms|KV 物理 MiB|空闲 GiB",data.setup.map(t=>tr([t.event,t.case||"",t.kind||"",F(t.begin),F(t.end),F(t.seconds!=null?t.seconds*1000:t.end-t.begin),F(t.kv?.physical_bytes/1048576),F(t.free_gib)])));
if(!data.replay.length)$("replay").hidden=true;
else $("replay").innerHTML='<h2>纯解码回放</h2><p>单独统计复用相同 KV 状态的解码回放。回放不参与上方请求时间线平均值。</p><a href="'+pre+'replays.csv">下载回放数据</a><div class="scroll">'+tab("起点 s|场景|KV|策略|轮次|预测轮数|提交数|耗时|TPOT|吞吐|异常卡数",data.replay.map(t=>tr([F(t.begin/1000,3),caption(t),nameOf(t.kind),nameOf(t.path),t.rep,t.steps,t.tokens,F(t.ms),F(t.ms*t.batch/t.tokens,4),F(1000*t.tokens/t.ms),t.bad_ranks],t.bad_ranks?'class="bad"':"")))+'</div>';
const installs=data.setup.filter(x=>x.event=="prefix_install"&&x.kv?.physical_pages>0);
if(installs.length){
 const lines=installs.map((t,i)=>{
  const k=t.kv,c=data.setup.find(x=>x.event=="prefix_install"&&x.case==t.case&&x.kind=="contiguous");
  const end=data.setup.find(x=>x.event=="pages_end"&&x.case==t.case&&x.kind==t.kind);
  const used=k.physical_bytes/k.dense_bytes;
  return {table:tr([label(t.case),k.page_bytes/1048576,k.physical_pages,k.aliases,F(k.physical_bytes/1048576),F(k.dense_bytes/1048576),pct(1-used),F(c?.end-c?.begin),F(t.end-t.begin),F(end?.kv.maps-k.maps,0),F(end?.kv.unmaps-k.unmaps,0)]),
   bars:tx(0,30*i+18,label(t.case))+rect(104,30*i+3,814,20,colors[0],"连续 KV")+rect(104,30*i+3,814*used,20,colors[1],"实际映射物理页")+tx(940,30*i+18,"节省 "+pct(1-used))};
 });
 $("layout").hidden=false;
 $("layout").innerHTML='<h2>KV 显存与前缀安装</h2><p>每次安装后按物理页去重。浅灰表示连续分配容量，绿色为该次 KV 实际占用。安装耗时单列。新增与解除映射统计从安装完成到场景结束。</p>'+svg(lines.map(x=>x.bars).join(""),30*lines.length)+'<div class="scroll">'+tab("场景|页 MiB|物理页|复用映射|实占 MiB|连续 MiB|节省|连续安装 ms|分页安装 ms|新增映射|解除映射",lines.map(x=>x.table))+'</div>';
}
if(data.replay.length){
 const pairs=scenes.map(s=>{
  const events=data.replay.filter(t=>id(t)==id(s));
  const values=["contiguous","paged"].flatMap(kind=>["base","tuned"].map(path=>{
   const r=events.filter(x=>x.path==path&&x.kind==kind);
   return r.length?r.reduce((sum,x)=>sum+x.batch*x.ms/x.tokens,0)/r.length:null;
  }));
  if(values.includes(null))return "";
  const [a,b,c,d]=values, bad=events.some(x=>x.bad_ranks);
  return tr([caption(s),...values.map(x=>F(x,5)),pct(1-c/a),pct(1-d/b),pct(1-d/c),pct(1-d/a)],bad?'class="bad"':"")
 }).filter(Boolean);
 if(pairs.length)$("replay").querySelector("p").insertAdjacentHTML("afterend",'<p>各列均为多轮 TPOT 算术平均。保持解码策略不变时的降幅衡量分页影响，固定分页后的降幅衡量调优影响。红底表示存在回放偏差。</p><div class="scroll">'+tab("场景|连续原策略|连续调优|分页原策略|分页调优|只分页 · 原策略|只分页 · 调优|分页后调优|组合降幅",pairs)+'</div>');
}
</script></body></html>
