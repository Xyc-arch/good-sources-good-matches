"""Format-free transfer: score each target label by log-likelihood under base+adapter."""
import argparse,json,os,random,collections,time
import numpy as np,torch
from transformers import AutoTokenizer,AutoModelForCausalLM
ap=argparse.ArgumentParser()
ap.add_argument('--model',required=True);ap.add_argument('--root',required=True);ap.add_argument('--out',required=True)
ap.add_argument('--n',type=int,default=500);ap.add_argument('--sources',default='');ap.add_argument('--seed',type=int,default=0)
ap.add_argument('--tok_budget',type=int,default=24000);ap.add_argument('--adapter_sub',default='adapters/{s}/adapter')
a=ap.parse_args()
T="yelp amazon MNLI CB COPA QQP RTE IMDB SST-2 dbpedia agnews yahoo MultiRC BoolQA WiC".split()
os.makedirs(a.out,exist_ok=True)
tok=AutoTokenizer.from_pretrained(a.model)
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.bfloat16).cuda().eval()
# ---- sample instances from the stored base-eval predictions
by=collections.defaultdict(lambda:collections.defaultdict(list))
with open(f'{a.root}/base_eval/all_tasks/predict_eval_predictions.jsonl') as f:
    for l in f:
        d=json.loads(l);g=d['Instance']['ground_truth'];g=g if isinstance(g,str) else g[0]
        by[d['Dataset']][g].append((d['Task'],d['Dataset'],d['Instance']))
rng=random.Random(a.seed);items=[];labels={}
for t in T:
    tot=sum(map(len,by[t].values()))
    labels[t]=sorted(g for g,v in by[t].items() if len(v)>=max(2,0.005*tot))
    pool=[(g,x) for g in labels[t] for x in by[t][g]]
    rng.shuffle(pool);pool=pool[:a.n]
    for g,x in pool: items.append((t,g,x))
bos=tok.bos_token or ''
seqs=[]  # (item_idx,label_idx,ids,n_prompt)
for ii,(t,g,(task,ds,ins)) in enumerate(items):
    pre=f'Task:{task}\nDataset:{ds}\n'+ins['instruction']
    try: text=pre.format(ins['sentence'])
    except Exception: text=pre
    p=tok(bos+text)['input_ids'][:512]
    for li,lab in enumerate(labels[t]):
        lid=tok(lab,add_special_tokens=False)['input_ids']
        seqs.append((ii,li,p+lid,len(p)))
order=sorted(range(len(seqs)),key=lambda i:len(seqs[i][2]))
batches=[];cur=[];mx=0
for i in order:
    L=len(seqs[i][2])
    if cur and max(mx,L)*(len(cur)+1)>a.tok_budget: batches.append(cur);cur=[];mx=0
    cur.append(i);mx=max(mx,L)
if cur: batches.append(cur)
print('items',len(items),'seqs',len(seqs),'batches',len(batches),flush=True)
json.dump({'labels':labels,'items':[(t,g) for t,g,_ in items]},open(f'{a.out}/meta.json','w'))
orig={}
def apply(sd):
    params=dict(model.named_parameters());scale=4.0
    groups=collections.defaultdict(dict)
    for k,v in sd.items():
        if 'lora' not in k: continue
        key=k.replace('base_model.model.','',1)
        for tag in ('loranew_A','loranew_B','lora_A','lora_B'):
            if f'.{tag}' in key:
                mod=key.split(f'.{tag}')[0];fam='new' if 'new' in tag else 'old';groups[(mod,fam)][tag[-1]]=v
    n=0
    for (mod,fam),ab in groups.items():
        if ab['A'].numel()==0 or ab['B'].numel()==0: continue
        w=params[mod+'.weight']
        if mod not in orig: orig[mod]=w.data.clone()
        w.data=w.data.float().add_(scale*(ab['B'].float().cuda()@ab['A'].float().cuda())).to(torch.bfloat16);n+=1
    return n
def restore():
    params=dict(model.named_parameters())
    for m,w in orig.items(): params[m+'.weight'].data=w.clone()
@torch.no_grad()
def run():
    S=np.zeros(len(seqs),dtype=np.float32);body=model.model;head=model.lm_head
    for b in batches:
        L=max(len(seqs[i][2]) for i in b)
        x=torch.full((len(b),L),tok.pad_token_id);m=torch.zeros((len(b),L),dtype=torch.long)
        for r,i in enumerate(b):
            ids=seqs[i][2];x[r,:len(ids)]=torch.tensor(ids);m[r,:len(ids)]=1
        h=body(input_ids=x.cuda(),attention_mask=m.cuda()).last_hidden_state
        rows=[];cols=[];tg=[];own=[]
        for r,i in enumerate(b):
            ids,np_=seqs[i][2],seqs[i][3]
            for c in range(np_,len(ids)):
                rows.append(r);cols.append(c-1);tg.append(ids[c]);own.append(i)
        lg=head(h[rows,cols]).float()
        lp=torch.log_softmax(lg,-1).gather(1,torch.tensor(tg).cuda()[:,None])[:,0].cpu().numpy()
        np.add.at(S,np.array(own),lp)
    return S
srcs=['__base__']+(a.sources.split(',') if a.sources else T)
idx=np.array([(s[0],s[1],len(s[2])-s[3]) for s in seqs],dtype=np.int32);np.save(f'{a.out}/index.npy',idx)
for s in srcs:
    o=f'{a.out}/{s}.npy'
    if os.path.exists(o): continue
    t0=time.time();restore();n=0
    if s!='__base__':
        sd=torch.load(os.path.join(a.root,a.adapter_sub.format(s=s),'adapter_model.bin'),map_location='cpu');n=apply(sd)
    S=run();np.save(o,S);print(s,'merged',n,'sec',round(time.time()-t0),flush=True)
