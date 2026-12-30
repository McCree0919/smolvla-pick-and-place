// Usage: node stage6c/test_dashboard.cjs --synthetic, or pass a packaged HTML path.
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const controllers=["servo","fixed","prior","grasp","wam"];
function fixture(passed){
  // Purely synthetic numbers exercise positive, negative and zero-width intervals.
  // This fixture only runs in memory, never in the packaged artifact.
  const rollouts=[];
  for(const condition of ["final","stress"])for(let task=0;task<10;task++)
    for(let init=0;init<24;init++)for(const seed of [42,137])for(const [index,arm] of controllers.entries()){
      const success=(task+init+seed+index)%9!==0;
      rollouts.push({condition,task,init,seed,arm,success,steps:success?150:280,queries:10,retries:0,
                     option:index,shared_from:"",transport_option:index===4?1:""});
    }
  function group(n){
    const comparisons={},arms={};
    for(const [i,candidate] of controllers.entries()){
      arms[candidate]={n,successes:n-5,success_rate:(n-5)/n,total_queries:10*n,mean_queries:10,mean_steps:150};
      for(const [j,reference] of controllers.slice(0,i).entries()){
        const delta_pp=(j-1)*1.2;
        comparisons[candidate+"_minus_"+reference]={candidate,reference,n_pairs:n,win:3,loss:1,tie:n-4,
          both_success:n-6,both_failure:2,delta_pp,ci95_pp:j===1?[0,0]:[delta_pp-.4,delta_pp+.4],delta_mean_queries:0};
      }
    }
    return {comparisons,arms};
  }
  const groups={};
  for(const k of ["final","stress","equal"]){
    const n=k==="equal"?960:480;
    groups[k]={...group(n),by_seed:{42:group(n/2),137:group(n/2)},by_block:{}};
    for(const b of ["A","B"])groups[k].by_block[b]={by_seed:{42:group(n/4),137:group(n/4)}};
  }
  const g=groups.equal,prev={arms:g.arms,passed,comparison:g.comparisons.wam_minus_servo};
  const score={transport_mm:12.1,retention_mse:.07};
  const checks=Object.fromEntries(["above_historical_97_5","strict_gain_each_seed","strict_gain_each_block",
    "nonnegative_each_condition","positive_equal_ci95_lower"].map(k=>[k,passed]));
  const result={groups,history:[prev,prev],rollouts,reused:0,stability:{passed,checks,condition_net:{final:1,stress:-2}},
    fit:{parameters:2000,validation:{prefixes:8,outcomes:96,model:score,no_context:score,shuffled_options:score,action_average:score}},
    candidate:"sample",bank_sha256:"sample",protocol:"sample",sources:{final:{sha256:"sample"},stress:{sha256:"sample"}}};
  const v={mp4:Buffer.from("0000ftyp").toString("base64"),events:[["align",40],["close",52],["place",96]],option:2,
    motion:null,gap:Array(151).fill(30),steps:150,queries:10,success:true};
  const clips=["final","stress"].map((split,i)=>({split,task:i,init:23,seed:137,outcomes:{fixed:true,grasp:false},
    servo:v,wam:{...v,motion:i?1:null,success:!i}}));
  return fs.readFileSync(path.join(__dirname,"dashboard.html"),"utf8")
    .replace("__RESULTS__",JSON.stringify(result)).replace("__CLIPS__",JSON.stringify(clips));
}
async function verify(page,expected){
  assert(!/__RESULTS__|__CLIPS__|\uFFFD/.test(page));
  assert(!/<(?:link|script)\b[^>]*\b(?:href|src)=/i.test(page));
  const ids=new Set([...page.matchAll(/id="(\w+)"/g)].map(x=>x[1]));
  const elements=new Map(),downloads=new Map();
  const document={
    getElementById(id){
      assert(ids.has(id)||["vservo","vwam"].includes(id),"No tag for "+id);
      if(!elements.has(id))elements.set(id,{value:"all",paused:true,pause(){this.paused=true},
        play(){this.paused=false;return Promise.resolve()},setAttribute(k,v){this[k]=v}});
      return elements.get(id);
    },
    createElement(kind){
      assert.equal(kind,"a");
      return {click(){downloads.set(this.download,this.href)}};
    }
  };
  const ctx=vm.createContext({document,Blob,URL:{createObjectURL:b=>b},setTimeout(){},cancelAnimationFrame(){},requestAnimationFrame(){return 1}});
  vm.runInContext(page.split("<script>")[1].split("</script>")[0],ctx,{timeout:10000});
  const el=x=>document.getElementById(x);
  const rows=id=>(el(id).innerHTML.match(/<tr class=/g)||[]).length;
  const filter=(id,v)=>{el(id).value=v;el(id).onchange()};
  const records=vm.runInContext("D.rollouts",ctx);
  const pass=vm.runInContext("D.stability.passed",ctx);
  if(expected!==undefined)assert.equal(pass,expected);
  assert.equal(el("verdict").textContent.includes("未达到"),!pass);
  assert.equal(rows("history"),3);
  assert.equal(rows("local"),4);
  assert.equal(rows("counts"),6);
  assert.equal(rows("motion"),6);
  for(const [group,n] of [["final",480],["stress",480],["equal",960]]){
    el("b"+group).onclick();
    assert.equal(rows("score"),5);
    assert.equal(rows("mechanism"),4);
    assert.equal(rows("contrasts"),10);
    assert.equal(rows("strata"),4);
    assert.equal((el("forest").innerHTML.match(/<circle/g)||[]).length,4);
    assert.equal(rows("grid"),n);
    for(const seed of ["42","137","all"]){
      filter("seed",seed);
      assert.equal(rows("objects"),10);
      assert.equal(rows("grid"),seed==="all"?n:n/2);
      filter("objectFilter","6");
      assert.equal(rows("grid"),seed==="all"?n/10:n/20);
      filter("objectFilter","all");
    }
    for(const type of ["win","loss"]){
      filter("outcome",type);
      if(expected===undefined) assert.equal(rows("grid"),vm.runInContext('D.groups.'+group+'.comparisons.wam_minus_servo.'+type,ctx),"pair count");
      else assert(rows("grid")>0 && rows("grid")<n);
    }
    filter("outcome","different");
    assert(rows("grid")<=n);
    filter("outcome","all");
  }
  const total=(el("caseId").innerHTML.match(/<option/g)||[]).length;
  assert(total>=2 && total<=3);
  for(let i=0;i<total;i++){
    filter("caseId",i);
    for(const id of ["vservo","vwam"]){
      const raw=Buffer.from(el(id).src.split(",")[1],"base64");
      assert.equal(raw.subarray(4,8).toString(),"ftyp");
    }
    el("scrub").value=55;el("scrub").oninput();
    assert(el("time").textContent.includes("55"));
    await el("play").onclick();await el("play").onclick();
    for(const [k,o] of elements)for(const f of ["textContent","innerHTML"])
      if(f in o)assert(!/undefined|null|Infinity|NaN/.test(o[f]),k+" "+f);
  }
  el("csv").onclick();
  const text=await downloads.get("SmolVLA_4800.csv").text();
  const lines=text.trim().split(/\r?\n/);assert.equal(lines.length,4801);
  const head=lines.shift().split(",");
  const unique=new Set(lines.map(s=>["condition","task","init","seed","arm"].map(c=>s.split(",")[head.indexOf(c)]).join("/")));
  assert.equal(unique.size,4800);
  assert.equal(records.length,4800);
  console.log(expected===undefined?"Scored":"Synthetic","dashboard checks passed for three groups, 10 contrasts, filters,",
              total*2,"clip headers, timeline controls and 4800 CSV records.");
}
async function main(){
  if(process.argv[2]==="--synthetic"){
    for(const value of [false,true])await verify(fixture(value),value);
  }else await verify(fs.readFileSync(process.argv[2],"utf8"));
}
main().catch(e=>{console.error(e);process.exitCode=1});
