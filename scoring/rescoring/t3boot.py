import pandas as pd,glob,os,numpy as np
G=pd.read_pickle('t3gold.pkl'); R='data/raw/t3/task3/task3/task3'
def yn(x):
  s=str(x).strip().lower().strip('.').strip(); return 1 if s=='yes' else 0
out=[]
for m in sorted(os.listdir(R)):
  for v in sorted(os.listdir(f'{R}/{m}')):
    for t in ['check-in','check-out','price','staff','facility']:
      cs=sorted(glob.glob(f'{R}/{m}/{v}/{t}/Contrary_P_Body_N/csv/*.csv'))
      ds=[pd.read_csv(c) for c in cs]
      ids=sorted(set.intersection(*[set(d.ID) for d in ds])) if len(ds)>1 else list(ds[0].ID)
      ids=[i for i in ids if i in G[t]]; g=np.array([G[t][i]=='Yes' for i in ids],int)
      P=np.array([[yn(x) for x in d.set_index('ID').loc[ids].iloc[:,-1]] for d in ds])
      rng=np.random.default_rng(0); n=len(ids); fs=[]
      for _ in range(2000):
        ix=rng.integers(0,n,n); gg=g[ix]; pp=P[:,ix]
        tp=(pp*gg).sum(1); fp=(pp*(1-gg)).sum(1); fn=((1-pp)*gg).sum(1)
        fs.append(np.mean(np.where(tp>0,2*tp/np.maximum(2*tp+fp+fn,1),0)))
      lo,hi=np.percentile(fs,[2.5,97.5]); out.append((m,v,t,n,(hi-lo)/2))
O=pd.DataFrame(out,columns=['m','v','t','n','hw'])
print(O.groupby(O.n>1000).hw.max()); print(O.sort_values('hw',ascending=False).groupby('t').head(2).to_string())
