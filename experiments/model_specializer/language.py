"""Actual local SmolLM2 forward passes. No Google code or external inference.
Prompt choice on development only. Supervised frozen-embedding head, no base weight update."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM,AutoTokenizer
from sklearn.linear_model import LogisticRegression
from protocol import SKILLS,keyword_plan

P = [
 ("plain", "Choose the robot action that matches the request. Answer A, B, C or D."),
 ("slot", "There are exactly two blocks, red and blue, and two destinations, left and right. First identify the requested block (not one to leave alone), then the intended destination (not one to avoid). Select the listed action with both correct. Answer only its letter."),
 ("examples", "Choose the requested action, not one excluded. Example: 'Red stays put while blue travels right.' means move blue right. Example: 'The right marker is excluded; carry red toward the remaining marker.' means move red left. Select the letter of the action that matches the request.")
]
def prompt(tok,r,kind):
 menu="\n".join(f"{'ABCD'[j]}. Move the {SKILLS[k][0]} block {SKILLS[k][1]}." for j,k in enumerate(r['options']))
 content=f"{P[kind][1]}\nRequest: {r['text']}\nActions:\n{menu}\nAnswer:"
 return tok.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True)
def batches(xs,n=12):
 for i in range(0,len(xs),n):yield xs[i:i+n]
def score_prompts(model,tok,rows,kind,ids):
 preds=[]; margins=[];start=time.perf_counter()
 for batch in batches(rows):
  encoded=tok([prompt(tok,r,kind) for r in batch],padding=True,return_tensors='pt',add_special_tokens=False)
  with torch.inference_mode():z=model(**encoded).logits[:,-1,ids].float()
  p=z.softmax(-1).numpy()
  for r,prob in zip(batch,p):
   preds.append(r['options'][int(prob.argmax())]);margins.append(float(np.sort(prob)[-1]-np.sort(prob)[-2]))
 return preds,margins,time.perf_counter()-start

def embeds(model,tok,rows):
 xs=[];start=time.perf_counter()
 for batch in batches(rows):
  inputs=tok(["Robot instruction: "+r['text']+"\nAction:" for r in batch],padding=True,return_tensors='pt')
  with torch.inference_mode():h=model.model(**inputs).last_hidden_state[:,-1,:].float()
  xs.append(h.numpy())
 return np.concatenate(xs),time.perf_counter()-start

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);args=ap.parse_args()
 torch.set_num_threads(4);torch.manual_seed(0)
 rows=json.loads(Path('protocol.json').read_text())
 train=[r for r in rows if r['split']=='train'];dev=[r for r in rows if r['split']=='dev'];test=[r for r in rows if r['split']=='test']
 model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,torch_dtype=torch.float32).eval()
 tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True);tok.padding_side='left';tok.pad_token=tok.eos_token
 ids=[tok.encode(c,add_special_tokens=False) for c in 'ABCD'];assert all(len(i)==1 for i in ids),ids;ids=[i[0] for i in ids]
 dev_results={}; times={}
 for k,(name,_) in enumerate(P):
  pred,_,sec=score_prompts(model,tok,dev,k,ids)
  dev_results[name]=sum(p==r['goal'] for p,r in zip(pred,dev));times['dev_'+name]=sec
  print('development',name,dev_results[name],len(dev),round(sec,2),flush=True)
 best=max(range(len(P)),key=lambda k:dev_results[P[k][0]]) # tied retains simpler first
 plain,pm,times['test_plain']=score_prompts(model,tok,test,0,ids)
 if best==0: opt,om=plain,pm;times['test_optimized']=times['test_plain']
 else:opt,om,times['test_optimized']=score_prompts(model,tok,test,best,ids)
 X,secs=embeds(model,tok,train+dev+test);times['embeddings_all']=secs
 a,b=len(train),len(train)+len(dev);Y=np.array([r['goal'] for r in train]); yd=np.array([r['goal'] for r in dev])
 heads=[]
 for C in [.01,.1,1,10]:
  clf=LogisticRegression(C=C,max_iter=1000,random_state=0).fit(X[:a],Y)
  heads.append((float(np.mean(clf.predict(X[a:b])==yd)),C,clf))
 acc,C,head=max(heads,key=lambda x:x[0])
 adapted=head.predict(X[b:]).tolist()
 # Predefined hybrid: if the grammar can resolve a simple request use it,
 # otherwise use adapted head. It is a fallback, not an independent safety verifier.
 results=[]
 for i,r in enumerate(test):
  rule=keyword_plan(r['text'])
  results.append(dict(id=r['id'],family=r['family'],goal=r['goal'],options=r['options'],plain=plain[i],optimized=opt[i],adapted=adapted[i],rule=rule,
   hybrid=rule if rule is not None else adapted[i],agreement_only=adapted[i] if rule is not None and rule==adapted[i] else None,
   plain_margin=pm[i],optimized_margin=om[i]))
 out=dict(model='HuggingFaceTB/SmolLM2-135M-Instruct',revision='12fd25f77366fa6b3b4b768ec3050bf629380bac',
   parameters=sum(p.numel() for p in model.parameters()),head_parameters=head.coef_.size+head.intercept_.size,
   head_C=C,head_dev_correct=int(round(acc*len(dev))),head_dev_candidates={str(c):a for a,c,_ in heads},
   dev_prompt_correct=dev_results,selected_prompt=P[best][0],token_ids=ids,versions=dict(torch=torch.__version__,transformers=transformers.__version__),
   timings_s=times,test=results)
 Path('language-results.json').write_text(json.dumps(out,indent=2)+'\n')
 for m in ['plain','optimized','adapted','rule','hybrid','agreement_only']:
  print(m,sum(r[m]==r['goal'] for r in results),sum(r[m] is not None for r in results),len(results),flush=True)
 print('selected',P[best][0], 'head',C,'timings',times,flush=True)

if __name__=='__main__':main()
