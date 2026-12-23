import {inspect} from './engine.js'
self.onmessage=async e=>{
 try{postMessage({report:await inspect(e.data,progress=>postMessage({progress}))})}
 catch(err){postMessage({error:String(err.message).slice(0,320)})}
}
