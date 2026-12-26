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
test('shared links pin only a valid public dataset and revision',async()=>{
 const {readLink,shareLink}=await import('./share.js')
 const sha='c'.repeat(40)
 const link=shareLink('https://rumirobotics.com/diagnose/?token=SECRET#old','lerobot/pusht',sha)
 assert.equal(readLink(new URL(link).search),'https://huggingface.co/datasets/lerobot/pusht/tree/'+sha)
 assert.ok(!link.includes('SECRET'))
 assert.throws(()=>readLink('?dataset=https%3A%2F%2Fevil.test%2Fa%2Fb'))
 assert.throws(()=>readLink('?dataset=a%2Fb&revision=main'))
})
test('sample selection is bounded deterministic and spread across paths',async()=>{
 const {sampleTables}=await import('./engine.js')
 const f=Array.from({length:100},(_,i)=>({rfilename:'data/'+String(i).padStart(3,'0')+'.parquet',size:1024}))
 const a=sampleTables(f)
 assert.equal(a.length,8);assert.deepEqual(a,sampleTables(f.toReversed()))
 assert.notEqual(a[0].rfilename,a.at(-1).rfilename)
 assert.ok(a.reduce((s,x)=>s+x.size,0)<=24*1048576)
 assert.deepEqual(sampleTables([{size:40*1048576}]),[])
})

// Tiny synthetic Parquet with a deliberate missing frame, generated with PyArrow.
test('sample reads actual motion rows but never claims dataset-wide checks',async t=>{
 const bytes=Buffer.from('UEFSMRUEFRAVEEwVAhUAEgAAAAAAAAAAAAAVABUSFRIsFQYVEBUGFQYcGAgAAAAAAAAAABgIAAAAAAAAAAAWACgIAAAAAAAAAAAYCAAAAAAAAAAAEREAAAACAAAABgEBBgAVBBUwFTBMFQYVABIAAAAAAAAAAAAAAQAAAAAAAAADAAAAAAAAABUAFRQVFCwVBhUQFQYVBhwYCAMAAAAAAAAAGAgAAAAAAAAAABYAKAgDAAAAAAAAABgIAAAAAAAAAAAREQAAAAIAAAAGAQIDJAAVBBUYFRhMFQYVABIAAAAAgD8AAABAAABAQBUAFSAVICwVBhUQFQYVBhwYBAAAQEAYBAAAgD8WACgEAABAQBgEAACAPxERAAAAAgAAAAYAAgAAAAYDAgMkABUEFRgVGEwVBhUAEgAAAAAAAAAAgD8AAABAFQAVIBUgLBUGFRAVBhUGHBgEAAAAQBgEAAAAgBYAKAQAAABAGAQAAACAEREAAAACAAAABgACAAAABgMCAyQAFQQVMBUwTBUGFQASAAAAAAAAAAAAAJqZmZmZmbk/MzMzMzMz0z8VABUUFRQsFQYVEBUGFQYcGAgzMzMzMzPTPxgIAAAAAAAAAIAWACgIMzMzMzMz0z8YCAAAAAAAAACAEREAAAACAAAABgECAyQAFQQZrDUAGAZzY2hlbWEVCgAVBCUCGA1lcGlzb2RlX2luZGV4ABUEJQIYC2ZyYW1lX2luZGV4ADUCGBFvYnNlcnZhdGlvbi5zdGF0ZRUCFQZMPAAAADUEGARsaXN0FQIAFQglAhgHZWxlbWVudAA1AhgGYWN0aW9uFQIVBkw8AAAANQQYBGxpc3QVAgAVCCUCGAdlbGVtZW50ABUKJQIYCXRpbWVzdGFtcAAWBhkcGVwmABwVBBk1AAYQGRgNZXBpc29kZV9pbmRleBUAFgYWvAEWvAEmNCYIHBgIAAAAAAAAAAAYCAAAAAAAAAAAFgAoCAAAAAAAAAAAGAgAAAAAAAAAABERABksFQQVABUCABUAFRAVAgA8KQYZJgAGAAAAJgAcFQQZNQAGEBkYC2ZyYW1lX2luZGV4FQAWBhbeARbeASaQAibEARwYCAMAAAAAAAAAGAgAAAAAAAAAABYAKAgDAAAAAAAAABgIAAAAAAAAAAAREQAZLBUEFQAVAgAVABUQFQIAPCkGGSYABgAAACYAHBUIGTUABhAZOBFvYnNlcnZhdGlvbi5zdGF0ZQRsaXN0B2VsZW1lbnQVABYGFrIBFrIBJtYDJqIDHBgEAABAQBgEAACAPxYAKAQAAEBAGAQAAIA/EREAGSwVBBUAFQIAFQAVEBUCADwpJgYAGUYAAAAGAAAAJgAcFQgZNQAGEBk4BmFjdGlvbgRsaXN0B2VsZW1lbnQVABYGFrIBFrIBJogFJtQEHBgEAAAAQBgEAAAAgBYAKAQAAABAGAQAAACAEREAGSwVBBUAFQIAFQAVEBUCADwpJgYAGUYAAAAGAAAAJgAcFQoZNQAGEBkYCXRpbWVzdGFtcBUAFgYW3gEW3gEm0gYmhgYcGAgzMzMzMzPTPxgIAAAAAAAAAIAWACgIMzMzMzMz0z8YCAAAAAAAAACAEREAGSwVBBUAFQIAFQAVEBUCADwpBhkmAAYAAAAW3AcWBiYIFtwHABkcGAxBUlJPVzpzY2hlbWEY4AQvLy8vLzhBQkFBQVFBQUFBQUFBS0FBd0FCZ0FGQUFnQUNnQUFBQUFCQkFBTUFBQUFDQUFJQUFBQUJBQUlBQUFBQkFBQUFBVUFBQUJNQVFBQUJBRUFBSlFBQUFBNEFBQUFCQUFBQU5qKy8vOEFBQUVERUFBQUFCd0FBQUFFQUFBQUFBQUFBQWtBQUFCMGFXMWxjM1JoYlhBQUFBQkMvLy8vQUFBQ0FBai8vLzhBQUFFTUZBQUFBQndBQUFBRUFBQUFBUUFBQUJRQUFBQUdBQUFBWVdOMGFXOXVBQUNjLy8vL05QLy8vd0FBQVFNUUFBQUFHQUFBQUFRQUFBQUFBQUFBQkFBQUFHbDBaVzBBQUFBQW12Ly8vd0FBQVFCZy8vLy9BQUFCREJRQUFBQXNBQUFBQkFBQUFBRUFBQUFrQUFBQUVRQUFBRzlpYzJWeWRtRjBhVzl1TG5OMFlYUmxBQUFBQkFBRUFBUUFBQUNjLy8vL0FBQUJBeEFBQUFBY0FBQUFCQUFBQUFBQUFBQUVBQUFBYVhSbGJRQUFCZ0FJQUFZQUJnQUFBQUFBQVFETS8vLy9BQUFCQWhBQUFBQWNBQUFBQkFBQUFBQUFBQUFMQUFBQVpuSmhiV1ZmYVc1a1pYZ0F1UC8vL3dBQUFBRkFBQUFBRUFBVUFBZ0FCZ0FIQUF3QUFBQVFBQkFBQUFBQUFBRUNFQUFBQUNnQUFBQUVBQUFBQUFBQUFBMEFBQUJsY0dsemIyUmxYMmx1WkdWNEFBQUFDQUFNQUFnQUJ3QUlBQUFBQUFBQUFVQUFBQUFBQUFBQQAYIHBhcnF1ZXQtY3BwLWFycm93IHZlcnNpb24gMjUuMC4xGVwcAAAcAAAcAAAcAAAcAAAAlAUAAFBBUjE=','base64')
 const sha='d'.repeat(40)
 const responses=[Response.json({sha,siblings:[{rfilename:'meta/info.json'},{rfilename:'data/small.parquet',size:bytes.length}]}),Response.json({total_frames:350001,total_episodes:6000,fps:10,features:{'observation.state':{shape:[1]},action:{shape:[1]}}}),new Response(bytes)]
 t.mock.method(globalThis,'fetch',async()=>responses.shift())
 const r=await inspect('a/b',()=>{})
 assert.equal(r.sample.rows,3);assert.equal(r.sample.checkedTables,1);assert.equal(r.sample.episodes,1)
 assert.equal(r.lengths,undefined);assert.equal(r.duplicates,undefined)
 assert.equal(r.findings.find(x=>x.title==='Sampled table row integrity').status,'review')
 assert.equal(r.findings.find(x=>x.title==='Dataset-wide motion checks unverified').status,'unknown')
})
