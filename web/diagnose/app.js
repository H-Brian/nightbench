import {coverage,parse} from './engine.js'
import {readLink,shareLink} from './share.js'
const $=id=>document.getElementById(id),fmt=n=>n.toLocaleString('en-US')
let worker,timer,report
function finish(message=''){
 clearTimeout(timer)
 worker?.terminate()
 worker=null
 $('stop').hidden=true
 $('status').textContent=message
}
function reset(){
 finish()
 $('report').hidden=true
 report=null
 $('feedback').open=false
 for(const key of ['action','question'])$(key).value=''
 $('clear').selectedIndex=0
 $('message').textContent=''
}
$('url').oninput=()=>{reset();const u=new URL(location.href);u.search='';history.replaceState(null,'',u)}
$('stop').onclick=()=>finish('Cancelled.')
$('sample').onclick=()=>{reset();$('url').value='https://huggingface.co/datasets/lerobot/pusht';$('url').focus()}
$('example').onclick=async()=>{
 reset()
 const request=worker=new AbortController()
 request.terminate=()=>request.abort()
 try{
  const data=await (await fetch('example.json',{signal:request.signal})).json()
  if(worker===request)show(data,true)
 }catch{if(worker===request)finish('Could not load the saved report.')}
}
function start(){
 reset()
 try{const p=parse($('url').value);history.replaceState(null,'',shareLink(location.href,p.repo,p.revision))}
 catch(err){finish(err.message);return}
 $('stop').hidden=false
 $('status').textContent='Starting…'
 timer=setTimeout(()=>finish('Scan timed out. Try a smaller dataset or use the local Inspector.'),180000)
 const w=worker=new Worker('./worker.js',{type:'module'})
 w.onerror=()=>finish('Could not run the browser check. Try a current browser or use the local Inspector.')
 w.onmessage=({data})=>{
  if(worker!==w)return
  if(data.progress)$('status').textContent=data.progress
  else if(data.error)finish(data.error)
  else show(data.report,false)
 }
 w.postMessage($('url').value)
}
document.querySelector('form').onsubmit=e=>{e.preventDefault();start()}
const labels={review:'Review',unknown:'Unverified',ok:'Checked'}
function show(r,saved){
 finish()
 report={...r,savedExample:saved}
 if(saved){$('url').value='https://huggingface.co/datasets/'+r.repo;const u=new URL(location.href);u.search='?example=pusht';u.hash='';history.replaceState(null,'',u)}
 $('kind').textContent=(saved?'SAVED EXAMPLE':'LIVE CHECK')+' · '+(r.lengths?'MOTION ROWS CHECKED':r.sample?'SAMPLED MOTION CHECK':'PARTIAL REPORT')+' · '+r.checked.slice(0,10)+' UTC'
 $('name').textContent=r.repo
 $('revision').href='https://huggingface.co/datasets/'+r.repo+'/tree/'+r.revision
 $('revision').target='_blank';$('revision').rel='noopener noreferrer'
 $('revision').textContent='View source at '+r.revision.slice(0,10)+' ↗'
 $('stats').textContent='Declared · '+fmt(r.count)+' episodes · '+fmt(r.frames)+' frames · '+(r.fps??'?')+' fps · '+r.cameras.length+(r.cameras.length===1?' camera feature':' camera features')
 $('sample-coverage').hidden=!r.sample
 if(r.sample)$('sample-coverage').textContent='Sample scope: '+fmt(r.sample.rows)+' / '+fmt(r.frames)+' declared rows across '+fmt(r.sample.checkedTables)+' / '+fmt(r.tables)+' motion tables. '+fmt(r.sample.episodes)+' episode IDs observed; some episodes may be incomplete. No dataset-wide duplicate, split, or training-coverage clearance.'
 if(!saved)history.replaceState(null,'',shareLink(location.href,r.repo,r.revision))
 $('summary').textContent=Object.entries(labels).map(([k,v])=>v+' '+r.findings.filter(f=>f.status===k).length).join('  /  ')
 $('cards').replaceChildren()
 for(const k of Object.keys(labels))for(const f of r.findings.filter(x=>x.status===k)){
  const card=document.createElement('article')
  function put(tag,t){const el=document.createElement(tag);el.textContent=t;card.append(el);return el}
  put('small',labels[k].toUpperCase()).className=k
  put('h3',f.title)
  put('p',f.evidence)
  put('p',f.next)
  const guide=put('a','How to check →');guide.href=new URL(f.link,'https://rumirobotics.com/').href;guide.target='_blank';guide.rel='noopener noreferrer'
  $('cards').append(card)
 }
 $('budget').hidden=!r.lengths
 if(r.lengths)calculate()
 $('report').hidden=false
 $('share-status').textContent=''
 $('name').focus({preventScroll:true})
 $('report').scrollIntoView()
}
function calculate(){
 const h=$('h').valueAsNumber,s=$('s').valueAsNumber
 if(![h,s].every(x=>Number.isInteger(x)&&x>=1&&x<=350000)){
  report.coverage=null
  $('result').textContent='Enter whole numbers from 1 to 350,000.'
  $('explain').textContent=''
  return
 }
 const c=report.coverage=coverage(report.lengths,h,s)
 $('result').textContent=fmt(c.used)+' of '+fmt(c.total)+' commands covered ('+(100*c.used/c.total).toFixed(1)+'%)'
 $('explain').textContent=fmt(c.starts)+' examples vs '+fmt(c.all)+' at stride 1. '+c.short+' episodes too short. Coverage counts frame positions across all splits. It cannot predict task success.'
}
$('h').oninput=$('s').oninput=calculate
$('print').onclick=()=>window.print()
$('share').onclick=async()=>{
 const url=report.savedExample?new URL('?example=pusht',location.href).href:shareLink(location.href,report.repo,report.revision)
 try{await navigator.clipboard.writeText(url);$('share-status').textContent=report.savedExample?'Copied a link to the saved example.':'Copied a link that reruns the pinned public revision.'}
 catch{$('share-status').textContent=url}
}
$('save').onclick=()=>{
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}))
 a.download='nightbench-'+report.repo.replace('/','-')+'-'+report.revision.slice(0,8)+'.json'
 a.click()
 setTimeout(()=>URL.revokeObjectURL(a.href),10000)
}
$('copy').onclick=async()=>{
 const note=['Nightbench diagnostic completed', 'Clear findings? '+$('clear').value,'Action taken — '+$('action').value,'Would pay to answer — '+$('question').value].join('\n')
 try{await navigator.clipboard.writeText(note);$('message').textContent='Copied. Nothing was sent. Paste it into the linked GitHub field report or email Rumi.'}
 catch{$('message').textContent=note}
}

// Query links take precedence over an optional Space tab hash.
try{
 const source=readLink(location.search)
 if(source){$('url').value=source;start()}
 else if(new URLSearchParams(location.search).get('example')==='pusht')$('example').click()
}catch(err){finish(err.message)}
