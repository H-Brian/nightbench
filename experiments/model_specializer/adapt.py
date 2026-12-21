"""Exploratory second phase: actual partial fine-tuning of last decoder block;
traditional text classifier baseline. Test prompts are held out of training,
but phase 2 was motivated by phase-1 aggregate results (not pristine confirmatory)."""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from language import P,prompt,batches
from protocol import SKILLS

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);args=p.parse_args()
 torch.set_num_threads(4);torch.manual_seed(17)
 rows=json.loads(Path('protocol.json').read_text())
 tr=[r for r in rows if r['split']=='train'];dv=[r for r in rows if r['split']=='dev'];te=[r for r in rows if r['split']=='test']
 first=json.loads(Path('language-results.json').read_text())
 k=next(i for i,(name,_) in enumerate(P) if name==first['selected_prompt'])
 model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,torch_dtype=torch.float32).eval()
 tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True);tok.padding_side='left';tok.pad_token=tok.eos_token
 ids=[tok.encode(c,add_special_tokens=False)[0] for c in 'ABCD']
 for par in model.parameters():par.requires_grad_(False)
 for par in model.model.layers[-1].parameters():par.requires_grad_(True)
 for par in model.model.norm.parameters():par.requires_grad_(True)
 trainable=[p for p in model.parameters() if p.requires_grad];ntrain=sum(p.numel() for p in trainable)
 opt=torch.optim.AdamW(trainable,lr=1e-4)
 def logits(batch):
  enc=tok([prompt(tok,r,k) for r in batch],padding=True,return_tensors='pt',add_special_tokens=False)
  h=model.model(**enc,use_cache=False).last_hidden_state[:,-1,:]
  return h@model.lm_head.weight[ids,:].T
 def predict(rs):
  with torch.no_grad():
   return [r['options'][p] for b in batches(rs,8) for r,p in zip(b,logits(b).argmax(1).tolist())]
 ydev=[r['goal'] for r in dv]
 val0=sum(p==y for p,y in zip(predict(dv),ydev));val=[val0];best=val0;best_epoch=0
 snap=lambda: [p.detach().clone() for p in trainable]
 saved=snap()
 rng=np.random.default_rng(42);st=time.perf_counter()
 for epoch in range(1,5):
  order=rng.permutation(len(tr))
  losses=[]
  for b in batches([tr[int(i)] for i in order],8):
   opt.zero_grad()
   z=logits(b);y=torch.tensor([r['options'].index(r['goal']) for r in b])
   loss=torch.nn.functional.cross_entropy(z,y);loss.backward();torch.nn.utils.clip_grad_norm_(trainable,1.0);opt.step();losses.append(float(loss.detach()))
  v=sum(p==y for p,y in zip(predict(dv),ydev));val.append(v)
  if v>best: best=v;best_epoch=epoch;saved=snap()
  print('epoch',epoch,'mean loss',round(float(np.mean(losses)),3),'dev',v,flush=True)
 with torch.no_grad():
  for param,weight in zip(trainable,saved):param.copy_(weight)
 start=time.perf_counter();partial=predict(te);infer=time.perf_counter()-start
 # Very cheap supervised baseline, same 48 examples. C + features chosen on dev.
 options=[]
 for analyzer,ngram in [('word',(1,2)),('char',(3,5))]:
  for C in [.1,1,10]:
   clf=make_pipeline(TfidfVectorizer(analyzer=analyzer,ngram_range=ngram),LogisticRegression(C=C,max_iter=1000,random_state=0))
   clf.fit([r['text'] for r in tr],[r['goal'] for r in tr]);n=sum(a==b for a,b in zip(clf.predict([r['text'] for r in dv]),ydev))
   options.append((n,analyzer,C,clf))
 n,an,C,clf=max(options,key=lambda x:x[0])
 st2=time.perf_counter();text=clf.predict([r['text'] for r in te]).tolist();text_sec=time.perf_counter()-st2
 out=dict(phase='exploratory after phase 1',trainable_parameters=ntrain,dev_correct_by_epoch=val,selected_epoch=best_epoch,
     selected_prompt=P[k][0],train_and_infer_s=time.perf_counter()-st,partial_inference_s=infer,
     tfidf_dev_candidates=[[int(a),b,c] for a,b,c,_ in options],tfidf_selected=dict(analyzer=an,C=C,dev_correct=int(n)),tfidf_inference_s=text_sec,
     test=[dict(id=r['id'],goal=r['goal'],partial_tuned=p,tfidf=t) for r,p,t in zip(te,partial,text)])
 Path('adapt-results.json').write_text(json.dumps(out,indent=2)+'\n')
 print('partial',sum(r['partial_tuned']==r['goal'] for r in out['test']),'tfidf',sum(r['tfidf']==r['goal'] for r in out['test']),'selected epoch',best_epoch,'trainable',ntrain,flush=True)
if __name__=='__main__': main()
