import test from 'node:test'
import assert from 'node:assert/strict'
import {parse,coverage,splits,inspect} from './engine.js'
test('Hub links, revisions and untrusted hosts',()=>{
 const sha='a'.repeat(40)
 assert.deepEqual(parse('https://huggingface.co/datasets/a/b/tree/'+sha+'/data'),{repo:'a/b',revision:sha})
 assert.equal(parse('a/b').repo,'a/b')
 for(const s of ['https://evil.test/a/b','a/../b','file:///etc','a/b/tree/dev'])assert.throws(()=>parse(s))
})
test('coverage matches explicit per-episode windows',()=>{
 for(let h=1;h<=12;h++)for(let s=1;s<=14;s++){
  const lengths=[1,5,21],seen=new Set()
  lengths.forEach((n,i)=>{for(let j=0;j+h<=n;j+=s)for(let k=j;k<j+h;k++)seen.add(i+'-'+k)})
  assert.equal(coverage(lengths,h,s).used,seen.size)
 }
})
test('split bounds and overlap',()=>{
 assert.equal(splits({train:'0:4',test:'4:6'},6).issues.length,0)
 assert.equal(splits({train:'0:4',test:'3:6',other:'5:8'},6).issues.length,2)
})
test('oversize dataset remains explicitly partial',async t=>{
 const responses=[{sha:'b'.repeat(40),siblings:[{rfilename:'meta/info.json'},{rfilename:'data/x.parquet',size:40000000}]},{total_frames:5,total_episodes:1,fps:10,features:{'observation.state':{shape:[1]},action:{shape:[1]}}}]
 t.mock.method(globalThis,'fetch',async()=>Response.json(responses.shift()))
 const r=await inspect('a/b',()=>{})
 assert.equal(r.lengths,undefined)
 assert.match(r.findings.at(-1).title,/limits/)
})
