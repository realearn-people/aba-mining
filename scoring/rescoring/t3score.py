import pandas as pd,glob,os,numpy as np
G=pd.read_pickle('./t3gold.pkl')
R='data/raw/t3/task3/task3/task3'
def yn(x):
  s=str(x).strip().lower().strip('.').strip()
  return 'Yes' if s in('yes','y') else 'No' if s in('no','n') else None
def f1(gt,pr):
  tp=((gt=='Yes')&(pr=='Yes')).sum(); fp=((gt=='No')&(pr=='Yes')).sum(); fn=((gt=='Yes')&(pr!='Yes')).sum()
  return 2*tp/(2*tp+fp+fn) if tp else 0.0
rows=[]
for m in sorted(os.listdir(R)):
  for v in sorted(os.listdir(f'{R}/{m}')):
    for t in ['check-in','check-out','price','staff','facility']:
      for c in sorted(glob.glob(f'{R}/{m}/{v}/{t}/Contrary_P_Body_N/csv/*.csv')):
        d=pd.read_csv(c); col=d.columns[-1]
        d['g']=d.ID.map(G[t]); d['pr']=d[col].map(yn)
        inv=d.pr.isna().sum()
        ok=d[d.pr.notna()&d.g.notna()]
        rows.append(dict(model=m,ver=v,topic=t,run=c[-5],n=len(d),invalid=inv,f1_mu=f1(ok.g,ok.pr),f1_strict=f1(d.g,d.pr.fillna('No'))))
D=pd.DataFrame(rows); D.to_csv('./t3_runs.csv',index=False)
S=D.groupby(['model','ver','topic']).agg(runs=('run','size'),inv=('invalid','sum'),mu=('f1_mu','mean'),sd=('f1_mu','std'),st=('f1_strict','mean')).reset_index()
P=S.pivot_table(index=['model','ver'],columns='topic',values='mu').round(3)
print(P.to_string())
print(S[S.inv>0].to_string())
print('max sd',S.sd.max())
