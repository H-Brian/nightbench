import {coverage} from './engine.js'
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
$('url').oninput=reset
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
document.querySelector('form').onsubmit=e=>{
 e.preventDefault()
 reset()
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
const labels={review:'Review',unknown:'Unverified',ok:'Checked'}
function show(r,saved){
 finish()
 report={...r,savedExample:saved}
 if(saved)$('url').value='https://huggingface.co/datasets/'+r.repo
 $('kind').textContent=(saved?'SAVED EXAMPLE':'LIVE CHECK')+' · '+(r.lengths?'MOTION ROWS CHECKED':'PARTIAL REPORT')+' · '+r.checked.slice(0,10)+' UTC'
 $('name').textContent=r.repo
 $('revision').href='https://huggingface.co/datasets/'+r.repo+'/tree/'+r.revision
 $('revision').textContent='View source at '+r.revision.slice(0,10)+' ↗'
 $('stats').textContent='Declared · '+fmt(r.count)+' episodes · '+fmt(r.frames)+' frames · '+(r.fps??'?')+' fps · '+r.cameras.length+' camera features'
 $('summary').textContent=Object.entries(labels).map(([k,v])=>v+' '+r.findings.filter(f=>f.status===k).length).join('  /  ')
 $('cards').replaceChildren()
 for(const k of Object.keys(labels))for(const f of r.findings.filter(x=>x.status===k)){
  const card=document.createElement('article')
  function put(tag,t){const el=document.createElement(tag);el.textContent=t;card.append(el);return el}
  put('small',labels[k].toUpperCase()).className=k
  put('h3',f.title)
  put('p',f.evidence)
  put('p',f.next)
  put('a','How to check →').href=f.link
  $('cards').append(card)
 }
 $('budget').hidden=!r.lengths
 if(r.lengths)calculate()
 $('report').hidden=false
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
$('save').onclick=()=>{
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}))
 a.download='nightbench-'+report.repo.replace('/','-')+'-'+report.revision.slice(0,8)+'.json'
 a.click()
 setTimeout(()=>URL.revokeObjectURL(a.href),10000)
}
$('copy').onclick=async()=>{
 const note=['Nightbench diagnostic completed', 'Clear findings? '+$('clear').value,'Action taken — '+$('action').value,'Would pay to answer — '+$('question').value].join('\n')
 try{await navigator.clipboard.writeText(note);$('message').textContent='Copied. Nothing was sent.'}
 catch{$('message').textContent=note}
}
