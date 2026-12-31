import {download,json,digest,requireThat as need} from './hub.js'
import {parquetMetadata,parquetSchema,read} from './parquet.js'
const MiB=1048576, vectors=['observation.state','action']
export function parse(s){
 const m=s.trim().match(/^(?:https:\/\/huggingface\.co\/datasets\/)?([\w-][\w.-]*\/[\w-][\w.-]*)(?:\/(?:tree|blob|resolve)\/(main|[a-f\d]{40})(?:\/[^?#]*)?|\/(?:viewer|README\.md)(?:\/[^?#]*)?)?\/?(?:[?#].*)?$/i)
 if(!m||m[1].includes('..')||m[1].length>200||s.includes('hf_')&&s.includes('token='))throw Error('Paste a public Hugging Face dataset URL or owner/dataset. Use main or a full commit ID.')
 return {repo:m[1],revision:m[2]?.length===40?m[2].toLowerCase():''}
}
export function coverage(lengths,h,s){
 let all=0,starts=0,used=0,short=0,total=0
 for(const n of lengths){
  const a=Math.max(0,n-h+1),k=Math.ceil(a/s)
  all+=a;starts+=k;total+=n
  if(k)used+=h+(k-1)*Math.min(s,h)
  else short++
 }
 return {horizon:h,stride:s,all,starts,used,total,short}
}
export function splits(obj,n){
 const sets=[],issues=[]
 for(const [name,range] of Object.entries(obj||{})){
  const m=String(range).match(/^(\d+):(\d+)$/)
  if(!m){issues.push(name+' has an unsupported range');continue}
  const a=+m[1],b=+m[2]
  if(a<0||a>=b||b>n){issues.push(name+' is out of bounds');continue}
  for(const other of sets)if(a<other.b&&b>other.a)issues.push(name+' overlaps '+other.name)
  sets.push({name,a,b})
 }
 return {sets,issues}
}
// Sort paths and spread candidate selection across the export; deterministic, not a random sample.
export function sampleTables(files,limit=8,bytes=24*MiB){
 const eligible=files.filter(f=>Number.isSafeInteger(f.size)&&f.size>0&&f.size<=bytes).sort((a,b)=>a.rfilename.localeCompare(b.rfilename))
 const n=Math.min(limit,eligible.length), picked=[]
 let remaining=bytes
 for(let i=0;i<n;i++){
  const f=eligible[Math.floor((i+.5)*eligible.length/n)]
  if(f.size<=remaining){picked.push(f);remaining-=f.size}
 }
 return picked
}
async function sampleMotion(r,data,base,widths,fps,progress,add){
 const selected=sampleTables(data)
 const scope=r.sample={selectedTables:selected.map(f=>f.rfilename),checkedTables:0,rows:0,episodes:0,skipped:[],bytes:0}
 const seen=new Set(),problems=[],times=[],missing=[]
 let remaining=24*MiB
 for(const f of selected){
  progress('Sample: checking '+(scope.checkedTables+1)+' of '+selected.length+' selected tables…')
  try{
   need(f.rfilename.split('/').every(p=>p&&p!=='.'&&p!=='..'),'Invalid table path.')
   const buffer=await download(base+f.rfilename.split('/').map(encodeURIComponent).join('/'),remaining)
   remaining-=buffer.byteLength;scope.bytes+=buffer.byteLength
   need(buffer.byteLength===f.size&&(!f.lfs?.sha256||await digest(buffer)===f.lfs.sha256),'Size or hash mismatch.')
   const meta=parquetMetadata(buffer),num=Number(meta.num_rows)
   need(Number.isSafeInteger(num)&&num>0&&scope.rows+num<=50000&&num*(widths[0]+widths[1])<=4000000,'Sample row limit reached.')
   const names=parquetSchema(meta).children.map(x=>x.element.name)
   const columns=['episode_index','frame_index',...vectors]
   need(columns.every(k=>names.includes(k)),'Required motion columns missing.')
   if(names.includes('timestamp'))columns.push('timestamp')
   let expanded=0
   for(const g of meta.row_groups)for(const c of g.columns)if(columns.includes(c.meta_data.path_in_schema[0])){
    expanded+=Number(c.meta_data.total_uncompressed_size)
    need(expanded<=48*MiB&&Number(c.meta_data.num_values)<=4000000,'Decoded sample exceeds memory limit.')
   }
   const rows=await read(buffer,columns,meta)
   need(rows.length===num,'Incomplete table read.')
   let previous=null
   for(const row of rows){
    const id=Number(row.episode_index),frame=Number(row.frame_index)
    if(row.episode_index==null||!Number.isSafeInteger(id)||id<0||id>=r.count||row.frame_index==null||!Number.isSafeInteger(frame)||frame<0){problems.push(f.rfilename+' has an invalid episode/frame ID');previous=null;continue}
    seen.add(id)
    if(!vectors.every((k,j)=>Array.isArray(row[k])&&row[k].length===widths[j]&&row[k].every(Number.isFinite)))problems.push('Episode '+id+' has invalid or unexpected motion values')
    if(previous&&previous.id===id&&frame!==previous.frame+1)problems.push('Episode '+id+' has nonconsecutive frame IDs in one sampled table')
    if(row.timestamp==null||!Number.isFinite(row.timestamp))missing.push(id)
    else if(previous&&previous.id===id&&frame===previous.frame+1&&Number.isFinite(previous.time)&&Number.isFinite(fps)&&fps>0&&(row.timestamp<=previous.time||Math.abs((row.timestamp-previous.time)*fps-1)>.1))times.push(id)
    previous={id,frame,time:row.timestamp}
   }
   scope.rows+=num;scope.checkedTables++
  }catch(err){scope.skipped.push({path:f.rfilename,reason:String(err.message).slice(0,140)})}
 }
 scope.episodes=seen.size
 const coverage=scope.rows+' of '+r.frames+' declared rows; '+scope.checkedTables+' of '+data.length+' tables. Some episodes may be incomplete.'
 add('unknown','Dataset-wide motion checks unverified',coverage,'Use the local Inspector for full-episode order, duplicates, split overlap, and training coverage. Sample selection is deterministic by table path, not statistically representative.')
 if(scope.rows){
  const brief=xs=>[...new Set(xs)].slice(0,6).join(' · ')
  add(problems.length?'review':'ok','Sampled table row integrity',coverage+' '+(problems.length?brief(problems):'No invalid IDs, consecutive-frame gaps, or nonfinite motion values detected within checked tables.'),'Inspect the sampled paths and check the entire local export. Table boundaries were not adjudicated.')
  add(times.length?'review':missing.length||!Number.isFinite(fps)||fps<=0?'unknown':'ok','Sampled adjacent timestamps',times.length?'Irregular adjacent times in episodes '+brief(times):missing.length?'Missing or invalid timestamps in sampled rows.':!Number.isFinite(fps)||fps<=0?'No valid declared frame rate for timestamp comparison.':'No irregular adjacent intervals detected in the sampled tables with valid timestamps.','Check actual video timestamps locally; sample results do not establish synchronization.','/video-boundary/')
 }
 return r
}
export async function inspect(input,progress){
 const {repo,revision}=parse(input)
 progress('Pinning the public revision…')
 const api=json(await download('api/datasets/'+repo+(revision?'/revision/'+revision:'')+'?blobs=true',8*MiB))
 need(!api.private&&!api.gated&&!api.disabled&&Array.isArray(api.siblings)&&/^[a-f0-9]{40}$/.test(api.sha)&&(!revision||api.sha===revision),'This check needs an ungated public dataset.')
 const files=api.siblings.map(f=>f.rfilename)
 need(files.includes('meta/info.json'),'This repository has no meta/info.json at its root. Choose a public LeRobot dataset.')
 const base='datasets/'+repo+'/resolve/'+api.sha+'/'
 progress('Reading LeRobot metadata…')
 const info=json(await download(base+'meta/info.json',2*MiB))
 const {total_frames:n,total_episodes:e,fps,features}=info
 need([n,e].every(k=>Number.isSafeInteger(k)&&k>0)&&features&&typeof features==='object','Missing or invalid LeRobot episode, frame, or feature metadata.')
 const r={repo,revision:api.sha,checked:new Date().toISOString(),frames:n,count:e,fps,version:info.codebase_version,robot:info.robot_type,license:api.cardData?.license,findings:[]}
 const add=(status,title,evidence,next,link='/inspect/')=>r.findings.push({status,title,evidence,next,link})
 const cameras=Object.entries(features).filter(([,f])=>['video','image'].includes(f?.dtype))
 const bad=[],notes=[]
 for(const [key,spec] of cameras){
  const rate=spec.video_info?.['video.fps']??spec.info?.['video.fps']??spec.fps
  const clips=files.filter(f=>f.startsWith('videos/')&&f.split('/').includes(key)&&/\.mp4$/i.test(f)).length
  notes.push(key+' · '+(spec.shape?.join?.(' × ')||'unknown shape')+' · '+(spec.dtype==='video'?clips+' MP4 file(s)':'embedded image'))
  if(spec.dtype==='video'&&!clips)bad.push(key+' has no matching MP4 path')
  if(rate!=null&&rate!==fps)bad.push(key+' declares '+rate+' fps vs '+fps)
  if(!Array.isArray(spec.shape)||spec.shape.length!==3||!spec.shape.every(x=>Number.isInteger(x)&&x>0))bad.push(key+' has an unusual shape')
 }
 r.cameras=notes
 add(bad.length?'review':notes.length?'ok':'unknown','Camera declarations',[...notes,...bad].join('\n')||'No image or video features declared.','Compare the first and last frames of each view with their commands. File paths alone cannot verify synchronization or camera roles.','/camera-views/')
 const split=splits(info.splits,e)
 add(split.issues.length?'review':split.sets.length>1?'ok':'unknown','Train and test separation', [...(split.sets.length===1?['Only one range declared. No second split to compare.']:[]),...split.sets.map(t=>t.name+' · episodes '+t.a+'–'+(t.b-1)),...split.issues].join('\n')||'No episode ranges declared.',split.issues.length?'Check ranges before scoring a model.':'Keep clips from the same recording together. Distinct IDs alone cannot rule out leakage.','/data-verification/')
 const data=api.siblings.filter(f=>/^data\/.+\.parquet$/.test(f.rfilename))
 const sizes=data.map(f=>f.size)
 r.tables=data.length
 r.bytes=sizes.every(Number.isSafeInteger)?sizes.reduce((a,b)=>a+b,0):null
 const widths=vectors.map(k=>features[k]?.shape?.[0])
 const validRate=Number.isFinite(fps)&&fps>0
 if(!validRate)add('review','Frame rate','No positive recording rate.','Check meta/info.json before interpreting timestamps.')
 if(!data.length||!widths.every(w=>Number.isSafeInteger(w)&&w>0)){
  add('review','Motion data','Expected data/*.parquet and vector shapes for observation.state and action.','Check the export path and feature names. Row checks and coverage are unavailable.')
  return r
 }
 if(data.length>48||r.bytes>32*MiB||n>350000||e>5000||widths.reduce((a,b)=>a+b)*n>16000000){
  if(sampleTables(data).length)return sampleMotion(r,data,base,widths,fps,progress,add)
  add('unknown','Motion tables exceed browser limits',data.length+' tables · '+n+' declared frames. No individually eligible table for sampling.','Run the local Inspector for frame and timestamp checks. No row, duplicate, or coverage results here.')
  return r
 }
 let budget=32*MiB,count=0
 const groups=new Map()
 try{
  for(const [i,f] of data.entries()){
   progress('Checking motion table '+(i+1)+' of '+data.length+'…')
   need(f.rfilename.split('/').every(p=>p&&p!=='.'&&p!=='..'),'Invalid file path.')
   const bytes=await download(base+f.rfilename.split('/').map(encodeURIComponent).join('/'),budget)
   budget-=bytes.byteLength
   need((f.size==null||bytes.byteLength===f.size)&&(!f.lfs?.sha256||await digest(bytes)===f.lfs.sha256),'Size or hash mismatch. Retry before using this report.')
   const meta=parquetMetadata(bytes),num=Number(meta.num_rows)
   need(Number.isSafeInteger(num)&&num>=0&&num+count<=350000,'Too many rows for browser checks.')
   const names=parquetSchema(meta).children.map(x=>x.element.name)
   const columns=['episode_index','frame_index',...vectors]
   need(columns.every(k=>names.includes(k)),'Required motion columns missing.')
   if(names.includes('timestamp'))columns.push('timestamp')
   let expanded=0
   for(const g of meta.row_groups)for(const c of g.columns)if(columns.includes(c.meta_data.path_in_schema[0])){
    expanded+=Number(c.meta_data.total_uncompressed_size)
    need(expanded<=96*MiB&&Number(c.meta_data.num_values)<=16000000,'Decoded motion data exceeds the browser limit.')
   }
   const rows=await read(bytes,columns,meta)
   need(rows.length===num,'Incomplete table read.')
   for(const row of rows){
    const id=Number(row.episode_index)
    need(row.episode_index!=null&&Number.isSafeInteger(id)&&id>=0,'Invalid episode ID.')
    if(!groups.has(id))groups.set(id,[])
    need(groups.size<=5000,'Episode limit reached.')
    groups.get(id).push(row)
    count++
   }
  }
 }catch(err){
  add('unknown','Motion scan incomplete',String(err.message).slice(0,220),'Retry or check the export locally. Counts, timestamps, duplicates, and coverage remain unverified.')
  return r
 }
 progress('Checking frame order, timestamps, and repeated motions…')
 const ids=[...groups.keys()].sort((a,b)=>a-b)
 const structure=[],time=[],missing=[],flat=[],hashes=new Map(),lengths=[]
 if(count!==n||groups.size!==e||ids.some((id,i)=>id!==i))structure.push('Expected '+e+' consecutive episodes and '+n+' rows. Read '+ids.length+' episodes and '+count+' rows.')
 for(const id of ids){
  const rows=groups.get(id)
  lengths.push(rows.length)
  if(rows.some((row,i)=>row.frame_index==null||Number(row.frame_index)!==i))structure.push('Episode '+id+' has missing, repeated, or out-of-order frame indices.')
  if(rows.some(row=>row.timestamp==null))missing.push(id)
  else if(validRate&&rows.some((row,i)=>!Number.isFinite(row.timestamp)||(i>0&&(row.timestamp<=rows[i-1].timestamp||Math.abs((row.timestamp-rows[i-1].timestamp)*fps-1)>.1))))time.push(id)
  if(!rows.every(row=>vectors.every((k,j)=>Array.isArray(row[k])&&row[k].length===widths[j]&&row[k].every(Number.isFinite)))){
   structure.push('Episode '+id+' has invalid state or action values or unexpected dimensions.');continue
  }
  if(rows.length>1&&rows.every(row=>row.action.every((v,j)=>v===rows[0].action[j])))flat.push(id)
  const values=new Float64Array(rows.length*(widths[0]+widths[1]))
  let offset=0
  for(const row of rows)for(const k of vectors){values.set(row[k],offset);offset+=row[k].length}
  const key=await digest(values)
  if(!hashes.has(key))hashes.set(key,[])
  hashes.get(key).push(id)
 }
 const brief=a=>a.slice(0,12).join(', ')+(a.length>12?' …':'')
 add(structure.length?'review':'ok','Recording integrity',structure.length?structure.slice(0,6).join('\n'):count+' rows match the metadata. Episode IDs, frame order, and finite state and action vectors checked.','Inspect affected exports before training. A valid table does not guarantee readable video.')
 add(time.length?'review':missing.length||!validRate?'unknown':'ok','Recording timestamps',!validRate?'Missing rate.':[(time.length?time.length+' episodes have irregular times. IDs '+brief(time):'No irregular intervals found in the episodes checked.'),missing.length?'No timestamp series for '+missing.length+' episodes.':''].join(' '),'Compare consecutive timestamps to 1/fps. The check allows 10% variation and does not read video presentation times.','/video-boundary/')
 if(structure.length)return r
 r.lengths=lengths
 const duplicates=[...hashes.values()].filter(a=>a.length>1)
 r.duplicates=duplicates
 const leaks=duplicates.filter(ids=>split.sets.filter(t=>ids.some(i=>i>=t.a&&i<t.b)).length>1)
 if(leaks.length)add('review','Matching motion across splits',leaks.length+' repeated groups span split ranges. Episode IDs '+brief(leaks.flat()),'Check source recording IDs and regroup before evaluating.','/data-verification/')
 add(duplicates.length?'review':'ok','Repeated demonstrations',duplicates.length?duplicates.length+' groups have identical state and action sequences.\n'+duplicates.slice(0,5).map(a=>'Episode IDs '+brief(a)).join('\n'):'No identical full state and action sequences among '+ids.length+' episodes.','Review matching recordings before splitting. Intentional repeats are possible. This comparison misses partial and near duplicates.','/data-verification/')
 add(flat.length?'review':'ok','Constant commands',flat.length?flat.length+' episodes repeat a single action vector. IDs '+brief(flat):'No multi-frame episode has identical commands throughout.','Check for intentional holds or a stalled command stream before excluding a recording.')
 return r
}
