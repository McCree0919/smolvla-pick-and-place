// python -B -m stage7c.test_report --sample | node stage7c/test_dashboard.cjs
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const page=fs.readFileSync(process.argv[2]||0,"utf8");
assert.ok(!/__(DATA|VIDEO)__|\uFFFD/.test(page));
assert.ok(!/<(?:script|link)\b[^>]*\b(?:src|href)=/i.test(page));
const mp4=page.match(/data:video\/mp4;base64,([^"]+)/);
assert.equal(Buffer.from(mp4[1],"base64").subarray(4,8).toString(),"ftyp");
const ids=new Set([...page.matchAll(/id="(\w+)"/g)].map(m=>m[1]));
const elements=new Map(),downloads=new Map();
const el=id=>{
  assert.ok(ids.has(id)||/^b(primary|clean|delay|object|random|platform)$/.test(id),"missing "+id);
  if(!elements.has(id))elements.set(id,{style:{},setAttribute(k,v){this[k]=v}});
  return elements.get(id);
};
const document={getElementById:el,createElement(kind){
  assert.equal(kind,"a");
  return {click(){downloads.set(this.download,this.href)}};
}};
const ctx=vm.createContext({document,Blob,URL:{createObjectURL:b=>b},setTimeout(){}});
vm.runInContext(page.split("<script>")[1].split("</script>")[0],ctx,{timeout:10000});
const D=vm.runInContext("D",ctx),S=D.studies;
const count=id=>(el(id).innerHTML.match(/<tr\b/g)||[]).length;
const filter=(id,v)=>{el(id).value=v;el(id).onchange()};
const fmt=n=>n.toLocaleString("zh-CN");
assert.equal(count("historyRows"),3);assert.equal(count("audit"),3);
assert.equal(count("trade"),3);assert.equal(count("pilot"),4);assert.equal(count("grid"),12);
assert.equal((el("forest").innerHTML.match(/<circle/g)||[]).length,4);
assert.equal(el("s2")["aria-pressed"],"true");
assert.equal(el("status").textContent.includes("未通过"),!S[2].result.passed);
assert.equal(el("rate").textContent,S[2].result.primary.arms.full.pct.toFixed(2)+"%");
assert.match(el("historyNote").textContent,/第二轮未达标/);
assert.match(el("mix").textContent,/20%.*80%/);
assert.match(el("priorNote").textContent,/训练集均值先验/);
let views=0;
for(const [idx,study] of S.entries()){
  el("s"+idx).onclick();
  const r=study.result;
  assert.equal(el("studyLabel").textContent.includes("未达到"),!r.passed);
  assert.equal(count("sensitivity"),idx===1?3:4);
  assert.equal(count("panelRows"),idx===1?2:5);
  assert.equal((el("gates").innerHTML.match(/class="check"/g)||[]).length,Object.keys(r.gates).length);
  assert.equal((el("gates").innerHTML.match(/未通过/g)||[]).length,Object.values(r.gates).filter(x=>!x).length);
  assert.equal((el("panels").innerHTML.match(/<button/g)||[]).length,idx===1?3:6);
  for(const [key,p] of Object.entries({primary:r.primary,...r.panels})){
    el("b"+key).onclick();views++;
    assert.equal(count("scores"),r.arms.length);
    assert.equal(count("comparisons"),Object.keys(p.comparisons).length);
    assert.equal(count("groups"),key==="object"?5:10);
    assert.equal(count("caseRows"),12);
    assert.ok(el("page").textContent.startsWith(fmt(p.n)+" "));
    el("next").onclick();assert.match(el("page").textContent,/第 2 /);
    el("prev").onclick();assert.equal(el("prev").disabled,true);
    for(const s of ["42","137"]){
      filter("seed",s);assert.ok(el("page").textContent.startsWith(fmt(p.n/2)+" "));
    }
    filter("seed","all");
    filter("object",vm.runInContext("grouped()[0]",ctx));
    assert.ok(el("page").textContent.startsWith(fmt(p.n/(key==="object"?5:10))+" "));
    filter("object","all");
    for(const arm of r.arms.filter(x=>x!=="full")){
      filter("against",arm);
      const c=p.comparisons["full_minus_"+arm];
      for(const [mode,n] of [["win",c.wins],["loss",c.losses],["diff",c.wins+c.losses],["miss",p.arms.full.failures]]){
        filter("outcome",mode);assert.ok(el("page").textContent.startsWith(fmt(n)+" "),key+" "+arm+" "+mode);
      }
      filter("outcome","all");
    }
    for(const node of elements.values())assert.doesNotMatch((node.innerHTML||"")+(node.textContent||""),/undefined|NaN/);
  }
  filter("outcome","loss");el("download").onclick();
}
assert.equal(views,15);
el("downloadAll").onclick();
async function verify(){
  const csv=await downloads.get("SmolVLA_Stage7_all.csv").text();
  const [head,...rows]=csv.trimEnd().split("\r\n");
  assert.equal(head,"study,panel,task,init,seed,arm,success");assert.equal(rows.length,81920);
  const keys=new Set(),counts={};
  for(const row of rows){
    const [round,panel,task,init,seed,arm,hit]=row.split(",");
    assert.ok(["0","1"].includes(hit));
    keys.add([round,panel,task,init,seed,arm].join("/"));
    const group=[round,panel,arm].join("/");
    counts[group]=(counts[group]||0)+Number(hit);
  }
  assert.equal(keys.size,rows.length);
  for(const [idx,study] of S.entries()){
    const local=await downloads.get("SmolVLA_Stage7_"+(idx+1)+".csv").text();
    const selected=rows.filter(r=>r.startsWith((idx+1)+","));
    assert.equal(selected.length,[28160,15360,38400][idx]);
    assert.equal(local,[head,...selected,""].join("\r\n"));
    for(const [panel,p] of Object.entries(study.result.panels))
      for(const arm of study.result.arms)assert.equal(counts[[idx+1,panel,arm].join("/")],p.arms[arm].success);
  }
  console.log("Three independent studies, 15 views, all gates, case filters, MP4 header and 81,920 CSV records verified.");
}
verify().catch(e=>{console.error(e);process.exitCode=1});
