// The query stores a public dataset ID and, when known, a full commit SHA.
// Never copy an arbitrary input URL or query string to the address bar.
import {parse} from './engine.js'
export function readLink(search){
 const q=new URLSearchParams(search)
 if(!q.has('dataset'))return null
 const dataset=q.get('dataset'),revision=q.get('revision')
 if(!dataset||!/^[-\w][-\w.]*\/[-\w][-\w.]*$/.test(dataset)||revision&&!/^[a-f0-9]{40}$/i.test(revision))throw Error('Invalid shared report link. Paste a public dataset ID.')
 const parsed=parse(dataset+(revision?'/tree/'+revision:''))
 return 'https://huggingface.co/datasets/'+parsed.repo+(parsed.revision?'/tree/'+parsed.revision:'')
}
export function shareLink(base,repo,revision){
 const parsed=parse(repo+(revision?'/tree/'+revision:''))
 const url=new URL(base)
 url.search='';url.hash=''
 url.searchParams.set('dataset',parsed.repo)
 if(parsed.revision)url.searchParams.set('revision',parsed.revision)
 return url.href
}
