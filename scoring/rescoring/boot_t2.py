import openpyxl,glob,numpy as np,json
root='data/original_outputs/Task2/Task2, Evaluation Score'
rng=np.random.default_rng(0);B=2000;out={}
for md in ['gemini','gpt_4o','Qwen2.5_7b','Gemma3_4b','deepseek']:
  for shot in ['0-shot','1-shot']:
    runs=[]
    for t in ['Test1','Test2','Test3']:
      d={}
      for f in glob.glob(f'{root}/{md}/{shot}/*_eval.xlsx'):
        ws=openpyxl.load_workbook(f,read_only=True,data_only=True)[t]
        for i,r in enumerate(ws.iter_rows(values_only=True)):
          if i==0 or r[0] is None: continue
          k=int(float(r[0])); c=d.setdefault(k,[0,0,0,0])
          for j,col in enumerate((4,5,7,8)): c[j]+=float(r[col] or 0)
      runs.append(d)
    ids=sorted(set().union(*[r.keys() for r in runs]))
    M=np.array([[r.get(i,[0,0,0,0]) for i in ids] for r in runs])
    def f1(S):
      p=S[...,0]/S[...,1]; rr=S[...,2]/S[...,3]; return 2*p*rr/(p+rr)
    pt=f1(M.sum(1))
    idx=rng.integers(0,len(ids),(B,len(ids))); cnt=np.stack([np.bincount(x,minlength=len(ids)) for x in idx])
    bf=f1(np.einsum('bi,rik->brk',cnt,M)).mean(1)
    out[f'{md}|{shot}']=dict(mean=pt.mean(),sd=pt.std(ddof=1),lo=np.percentile(bf,2.5),hi=np.percentile(bf,97.5),n=len(ids))
    print(md,shot,'%.3f sd %.4f CI [%.3f,%.3f] n%d'%(pt.mean(),pt.std(ddof=1),*np.percentile(bf,[2.5,97.5]),len(ids)))
json.dump(out,open('./t2.json','w'),indent=1)
