import pandas as pd,glob
B='data/original_outputs/Task3/Task3, Evaluation Score'
G={}
for t in ['check-in','check-out','price','staff']:
  m={}
  for f in glob.glob(f'{B}/{t}/*/*/Contrary(P)Body(N).xlsx'):
    for k,d in pd.read_excel(f,sheet_name=None).items():
      if 'Vote' not in d: continue
      for i,v in zip(d.ID,d.Vote):
        if pd.notna(v):
          if i in m and m[i]!=v: print('CONFLICT',t,i)
          m[i]=v
  G[t]=m; print(t,len(m),pd.Series(m).value_counts().to_dict())
pd.to_pickle(G,'./t3gold.pkl')
# ID alignment check
P='data/original_outputs/Task3/Task 3, Evaluate LLM_s Performance (CLAR Prompt)'
R='data/raw/t3/task3/task3/task3/gemma4_31b/contrary_v1'
for t,mt in [('check-in','checkin'),('check-out','checkout'),('price','price'),('staff','staff')]:
  f=glob.glob(f'{P}/Gpt-4o/Task3_0shot/*_{mt}/Contrary(P)Body(N)/*.xlsx')[0]
  a=pd.read_excel(f); c=[x for x in a.columns]; 
  b=pd.read_csv(glob.glob(f'{R}/{t}/Contrary_P_Body_N/csv/*run1.csv')[0])
  a=a.rename(columns={c[0]:'ID'})
  j=a.merge(b,on='ID',suffixes=('_m','_i'))
  pa=[x for x in a.columns if 'A' in x and 'Phrase' in x or x in('Assumption','A')]
  print(t,list(a.columns)[:6],len(a),len(b),len(j))
  ca=[x for x in j.columns if x.startswith('PhraseA')]; cb=[x for x in j.columns if x.startswith('PhraseB')]
  if len(ca)==2: print(' A match',(j[ca[0]]==j[ca[1]]).mean(),' B match',(j[cb[0]]==j[cb[1]]).mean())
