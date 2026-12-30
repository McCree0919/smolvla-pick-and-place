// Check the authored standalone script and data, without launching a browser.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const files = new Map();
const elements = new Map();
const html = fs.readFileSync(process.argv[2], 'utf8');
assert(!/__DATA__|__MOVIES__|�/.test(html));
assert(!/<(?:script|link)\b[^>]*\b(?:src|href)=/i.test(html));
const ids = new Set(Array.from(html.matchAll(/\bid="([a-zA-Z]+)"/g), m=>m[1]));
const document = {
    getElementById(id) {
        assert(ids.has(id) || ['fixed10','full','playGuard','extra_full','extra_guarded'].includes(id), 'Unknown element '+id);
        if(!elements.has(id)) elements.set(id,{value:'all',setAttribute(k,v){this[k]=v}});
        return elements.get(id);
    },
    querySelectorAll(){return []},
    createElement(tag) {
        assert.equal(tag,'a');
        return {click(){files.set(this.download,this.href)}};
    }
};
const sandbox = vm.createContext({document, Blob, URL:{createObjectURL:b=>b}, setTimeout:()=>{}});
vm.runInContext(html.split('<script>')[1].split('</script>')[0],sandbox,{timeout:5000});
const el=k=>document.getElementById(k);
const count=k=>(el(k).innerHTML.match(/<tr class=/g)||[]).length;
for(const [button,n] of [['normal',60],['fault',20],['normal',60]]) {
    el(button).onclick();
    assert.equal(count('overall'),6);
    assert.equal(count('comparisons'),5);
    assert.equal(count('extraCompare'),4);
    assert.equal(count('follow'),5);
    assert.equal(count('wm'),4);
    assert.equal(count('closedLoop'),2);
    assert.equal(count('trials'),n);
    assert.equal(count('followTable'),40);
    for (const seed of ['42','137','all']) {
        el('seed').value=seed;
        el('seed').onchange();
        assert.equal(count('tasks'),10);
    }
    if(n===60){
        const one=el('extra_full').src;
        el('example').value='counter';el('example').onchange();
        assert.notEqual(one, el('extra_full').src);
        assert(el('condition').textContent.includes("90"));
        el('example').value='guard';el('example').onchange();
        assert(el('condition').textContent.includes("80"));
    }
    for(const id of ['fixed10','full','extra_full','extra_guarded']) {
        const data = Buffer.from(el(id).src.split(',')[1],'base64');
        assert.equal(data.subarray(4,8).toString(),'ftyp');
    }
    for(const [id,x] of elements) for(const key of ['innerHTML','textContent'])
        if(key in x)assert(!/undefined|null|NaN|Infinity/.test(x[key]), id);
}
el('csv').onclick();
files.get('SmolVLA_880.csv').text().then(text=>{
    const rows = text.split('\r\n');
    assert.equal(rows.length,881);
    const keys = rows.slice(1).map(row=>row.split(',').slice(0,6).join(','));
    assert.equal(new Set(keys).size,880);
    console.log("Verified both tabs, 3 seed filters, exact row counts, 8 embedded MP4s and 880 unique exported trials.");
});
