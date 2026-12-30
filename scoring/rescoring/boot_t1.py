import csv,glob,os,numpy as np,json
root='data/original_outputs/Task1/Task1_Evaluation_Score'
sub={'topic':'Task1_topic_evaluation','span':'Task1_cosine_evaluation','sent':'Task1_sentiment_evaluation'}
models=['Task1_gemini','Task1_Gpt-4o','Task1_qwen2.5-7b','Task1_gemma3-4b','Task1_deepseek-r1-7b']
rng=np.random.default_rng(0); B=2000
out={}
def load(f):
    d={}
    for r in csv.DictReader(open(f)):
        i=int(float(r['ID']))
        if i>785 or i==121: continue  # 121: no meaningful text
        c=d.setdefault(i,[0,0,0]); m=r['Matrix'].strip()
        if m=='TP':c[0]+=1
        elif m=='FP':c[1]+=1
        elif m=='FN':c[2]+=1
    return d
def f1(tp,fp,fn):
    p=np.divide(tp,tp+fp,out=np.zeros_like(tp,dtype=float),where=(tp+fp)>0); r=np.divide(tp,tp+fn,out=np.zeros_like(tp,dtype=float),where=(tp+fn)>0)
    return np.divide(2*p*r,p+r,out=np.zeros_like(p),where=(p+r)>0)
for task,folder in sub.items():
  for m in models:
    for shot in range(6):
      fs=sorted(glob.glob(f'{root}/{folder}/{m}/{shot}-shot/*.csv'))
      if not fs: continue
      runs=[load(f) for f in fs]
      ids=sorted(set().union(*[r.keys() for r in runs]))
      M=np.array([[r.get(i,[0,0,0]) for i in ids] for r in runs],dtype=float)  # runs x ids x 3
      tot=M.sum(1); point=f1(tot[:,0],tot[:,1],tot[:,2])
      idx=rng.integers(0,len(ids),(B,len(ids)))
      cnt=np.stack([np.bincount(idx[b],minlength=len(ids)) for b in range(B)])  # B x ids
      S=np.einsum('bi,rik->brk',cnt,M)  # B x runs x 3
      bf=f1(S[...,0],S[...,1],S[...,2]).mean(1)
      out[f'{task}|{m}|{shot}']=dict(mean=point.mean(),sd=point.std(ddof=1),lo=np.percentile(bf,2.5),hi=np.percentile(bf,97.5),n=len(ids),runs=len(fs))
json.dump(out,open('./t1.json','w'),indent=1)
for k,v in out.items():
    if k.split('|')[2] in('0','4','5','2'): print(k, '%.3f sd %.4f CI [%.3f,%.3f] n%d r%d'%(v['mean'],v['sd'],v['lo'],v['hi'],v['n'],v['runs']))
