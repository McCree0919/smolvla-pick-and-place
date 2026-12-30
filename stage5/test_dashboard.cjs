// Verify the packaged offline artifact without needing an installed browser or network.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const page=fs.readFileSync(process.argv[2],"utf8");
assert(!/__RESULTS__|__CLIPS__|�/.test(page));
assert(!/<(?:link|script)\b[^>]*\b(?:href|src)=/i.test(page));
const ids=new Set([...page.matchAll(/id="(\w+)"/g)].map(x=>x[1]));
const elements=new Map(),downloads=new Map();
const document={
  getElementById(id){
    assert(ids.has(id)||["vheuristic","vguided"].includes(id), "No tag for "+id);
    if(!elements.has(id)) elements.set(id,{value:"all",pause(){},setAttribute(k,v){this[k]=v}});
    return elements.get(id);
  },
  createElement(kind){
    assert.equal(kind,"a");
    return {click(){downloads.set(this.download,this.href)}};
  }
};
const ctx=vm.createContext({document,Blob,URL:{createObjectURL:b=>b},setTimeout(){},cancelAnimationFrame(){}});
vm.runInContext(page.split("<script>")[1].split("</script>")[0],ctx,{timeout:8000});
const el=x=>document.getElementById(x);
const rows=id=>(el(id).innerHTML.match(/<tr class=/g)||[]).length;
for(const [group,n] of [["final",120],["stress",120],["equal",240]]){
  el("b"+group).onclick();
  assert.equal(rows("score"),4);
  assert.equal(rows("mechanism"),3);
  assert.equal(rows("grid"),n);
  assert.equal(rows("strata"),4);
  for(const seed of ["all","42","137"]){
    el("seed").value=seed;el("seed").onchange();
    assert.equal(rows("objects"),10);
  }
}
const total=(el("caseId").innerHTML.match(/<option/g)||[]).length;
assert(total>=2 && total<=3);
for(let i=0;i<total;i++){
  el("caseId").value=i;el("caseId").onchange();
  for(const id of ["vheuristic","vguided"]){
    const raw=Buffer.from(el(id).src.split(",")[1],"base64");
    assert.equal(raw.subarray(4,8).toString(),"ftyp");
  }
  el("scrub").value=55;el("scrub").oninput();
  assert(el("time").textContent.includes("55"));
  for(const [k,o] of elements) for(const f of ["textContent","innerHTML"])
     if(f in o)assert(!/undefined|null|Infinity|NaN/.test(o[f]),k+" "+f);
}
el("csv").onclick();
downloads.get("SmolVLA_960.csv").text().then(text=>{
 const lines=text.trim().split(/\r?\n/);assert.equal(lines.length,961);
 const head=lines.shift().split(",");
 const unique=new Set(lines.map(s=>["condition","task","init","seed","arm"].map(c=>s.split(",")[head.indexOf(c)]).join("/")));
 assert.equal(unique.size,960);
 console.log("Verified 3 groups, 3 seed filters,",total*2,"embedded MP4s, timeline and all 960 CSV records.");
});
