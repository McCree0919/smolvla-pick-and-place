// python -B -m stage7.test_report --sample | node stage7/test_dashboard.cjs
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const html = fs.readFileSync(process.argv[2] || 0, "utf8");
assert.ok(!/__(DATA|VIDEO)__|\uFFFD/.test(html));
assert.ok(!/<(?:script|link)\b[^>]*\b(?:src|href)=/i.test(html));
const ids = new Set([...html.matchAll(/id="(\w+)"/g)].map(x=>x[1]));
const elements = new Map();
let csv;
const el=id=>{
  assert.ok(ids.has(id) || ["bprimary","bclean","bdelay","brandom","bobject","bplatform"].includes(id),"missing "+id);
  if(!elements.has(id))elements.set(id,{setAttribute(k,v){this[k]=v}});
  return elements.get(id);
};
const document={getElementById:el,createElement(name){assert.equal(name,"a");return {click(){csv=this.href}}}};
const ctx=vm.createContext({document,Blob,URL:{createObjectURL:b=>b},setTimeout(){}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx,{timeout:10000});
const d=vm.runInContext("D",ctx);
const count=id=>(el(id).innerHTML.match(/<tr\b/g)||[]).length;
const filter=(id,value)=>{el(id).value=value;el(id).onchange()};
assert.equal(el("verdict").textContent.includes("未通过"),!d.results.passed);
assert.equal((el("gates").innerHTML.match(/class="gate"/g)||[]).length,9);
assert.match(html,/仅含第一轮独立验证/);
assert.match(html,/源场景的位置提示/);
assert.match(html,/首次满足接触与位置条件即结束/);
assert.match(html,/沿用视觉定位和夹爪反馈/);
const contrasts=d.results.primary.comparisons;
const fixed=contrasts.full_minus_fixed,direct=contrasts.full_minus_direct;
const prior=contrasts.full_minus_prior,script=contrasts.full_minus_script;
const format=n=>n.toLocaleString("zh-CN");
const sign=(n,k=0)=>(n>0?"+":"")+n.toFixed(k);
const probability=p=>p<.0001?p.toExponential(3):Number(p.toPrecision(5)).toString();
for(const [id,c] of [["priorNote",prior],["attribution",script]]){
  const content=el(id).textContent;
  assert.ok(content.includes(c.net===0?"成功次数相同":(c.net>0?"多成功 ":"少成功 ")+format(Math.abs(c.net))+" 次"));
  assert.ok(content.includes(sign(c.pp,2)+" 个百分点"));
  assert.ok(content.includes("["+c.ci95_pp.map(v=>sign(v,2)).join(", ")+"]"));
}
const leaders=Math.max(...Object.values(d.results.primary.arms).map(o=>o.success));
assert.equal(el("priorNote").textContent.includes("本轮主实验最高值"),prior.base_success===leaders);
assert.equal(el("attribution").textContent.includes("这一区间包含零"),script.ci95_pp[0]<=0&&script.ci95_pp[1]>=0);
const sensitivity=el("sensitivity").textContent;
for(const c of [fixed,direct]){
  assert.ok(sensitivity.includes("单侧 p 值为 "+probability(c.p_greater)+"，按整项任务交换为 "+probability(c.p_task)+
    (c.p_task>d.results.alpha?"，高于":"，未超过")+"本轮阈值 "+d.results.alpha));
}
assert.equal(count("secondary"),3);
for(const key of ["random","object","platform"]){
  const p=d.results.panels[key];
  for(const k of ["full","fixed","prior"])assert.ok(el("secondary").innerHTML.includes(format(p.arms[k].success)+" / "+format(p.n)));
}
for(const n of [-7,0,7]){
  const words=vm.runInContext("winsText("+n+")",ctx);
  assert.equal(words,n===0?"成功次数相同":n>0?"多成功 7 次":"少成功 7 次");
}
for(const endpoints of [[0,1],[-1,0],[-2,1],[1,2],[-3,-1]])
  assert.equal(vm.runInContext("crossesZero({ci95_pp:"+JSON.stringify(endpoints)+"})",ctx),endpoints[0]<=0&&endpoints[1]>=0);
for(const [panel,n] of Object.entries({primary:2560,clean:1280,delay:1280,random:320,object:320,platform:320})){
  el("b"+panel).onclick();
  assert.equal(count("scoresBody"),8);assert.equal(count("paired"),8);
  assert.equal(count("groups"),panel==="object"?5:10);
  assert.equal(count("caseRows"),12);
  assert.ok(el("page").textContent.includes(n.toLocaleString("zh-CN")));
  el("next").onclick();assert.match(el("page").textContent,/第 2 /);
  el("prev").onclick();assert.equal(el("prev").disabled,true);
  filter("seed","137");assert.ok(el("page").textContent.includes((n/2).toLocaleString("zh-CN")));
  filter("seed","all");
  filter("object",vm.runInContext("grouped()[0]",ctx));
  assert.ok(el("page").textContent.startsWith(String(n/(panel==="object"?5:10))+" "));
  filter("object","all");
  for(const arm of d.results.arms.filter(a=>a!=="full")){
    filter("against",arm);
    const cmp=(panel==="primary"?d.results.primary:d.results.panels[panel]).comparisons["full_minus_"+arm];
    for(const [mode,k] of [["win","wins"],["loss","losses"]]){
      filter("outcome",mode);
      assert.ok(el("page").textContent.startsWith(cmp[k].toLocaleString("zh-CN")+" "));
    }
    filter("outcome","all");
  }
  for(const id of ["scoresBody","paired","groups","caseRows","training","summary","priorNote","attribution","sensitivity","secondary"])
    assert.doesNotMatch(el(id).innerHTML||el(id).textContent,/undefined|NaN/);
}
el("download").onclick();
csv.text().then(body=>{
  const rows=body.trim().split("\r\n");
  assert.equal(rows.length,28161);
  assert.equal(rows[0],"panel,task,init,seed,arm,success");
  assert.equal(new Set(rows).size,rows.length);
  for(const [panel,group] of Object.entries(d.results.panels)){
    for(const [arm,scores] of Object.entries(group.arms)){
      const matches=rows.filter(row=>row.startsWith(panel+",")&&row.endsWith(","+arm+",1"));
      assert.equal(matches.length,scores.success);
    }
  }
  console.log("Stage 7: six views, five meshes, all controls and 28,160 exported records verified.");
}).catch(err=>{console.error(err);process.exitCode=1});
