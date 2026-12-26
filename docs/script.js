const $=id=>document.getElementById(id),P=["baseline","diverse"],names={baseline:"Baseline",diverse:"Diversity-aware"};
// Fixed shuffled order so the same dots stay filled as the share changes.
const order=[...Array(100).keys()].map(i=>(i*37)%100);
P.forEach(p=>$("d-"+p).innerHTML="<i></i>".repeat(100));
function day(){const d=+$("day").value;$("dayv").textContent=d;P.forEach(p=>{const r=R.daily[p].bubble_rate[d-1],n=Math.round(r*100);
[...$("d-"+p).children].forEach((e,i)=>e.classList.toggle("on",order[i]<n));const t=`${names[p]}: ${(r*100).toFixed(1)}% in a bubble`;$("c-"+p).textContent=t;$("d-"+p).setAttribute("aria-label",t)})}
let timer;function stop(){clearInterval(timer);timer=0;$("play").textContent="Play"}
$("play").onclick=()=>{if(timer)return stop();if(+$("day").value===90)$("day").value=1;$("play").textContent="Pause";timer=setInterval(()=>{$("day").value=+$("day").value+1;day();if(+$("day").value>=90)stop()},100)};
$("day").oninput=()=>{stop();day()};
const rows=[["bubble_rate","Users in a bubble",100,"%"],["entropy","Weekly topic entropy",1,""],["engagement","Expected click-through",100,"%"],["exposure_gini","Exposure Gini",1,""]];
const f=([m,s],k,u)=>`${(m*k).toFixed(k>1?1:3)}${u} ± ${(s*k).toFixed(k>1?1:3)}`;
$("stats").innerHTML="<tr><th>Final week, mean ± sd over 5 seeds</th><th>Baseline</th><th>Diversity-aware</th></tr>"+rows.map(([c,n,k,u])=>`<tr><th>${n}</th><td>${f(R.stats.baseline[c],k,u)}</td><td>${f(R.stats.diverse[c],k,u)}</td></tr>`).join("");
function sweep(){const s=R.sweep[+$("lam").value];$("lamv").textContent=s.diversity;$("sweep").textContent=`Users in a bubble: ${(s.bubble_rate*100).toFixed(1)}%. Engagement change against baseline: ${s.engagement_change_pct.toFixed(1)}%. Weekly topic entropy: ${s.entropy.toFixed(2)}.`;$("lam").setAttribute("aria-valuetext",s.diversity)}
$("lam").oninput=sweep;
const line=(p,c)=>`<polyline fill="none" stroke="${c}" stroke-width="3" points="${R.daily[p].entropy.map((v,i)=>40+i*540/89+","+(220-v*200)).join(" ")}"/>`;
$("chart").innerHTML='<path d="M40 20V220H580" fill="none" stroke="currentColor"/><text x="8" y="24">1</text><text x="8" y="224">0</text><text x="290" y="250">day</text>'+line("baseline","#b23c0a")+line("diverse","#0f6b64")+'<text x="60" y="45">Green: diversity-aware. Orange: baseline.</text>';
day();sweep();
