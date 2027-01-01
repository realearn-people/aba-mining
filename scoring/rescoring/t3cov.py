import pandas as pd,glob,os,sys
R='data/raw/t3/task3/task3/task3'
rows=[]
for m in sorted(os.listdir(R)):
  for v in sorted(os.listdir(f'{R}/{m}')):
    for t in ['check-in','check-out','price','staff','facility']:
      cs=sorted(glob.glob(f'{R}/{m}/{v}/{t}/Contrary_P_Body_N/csv/*.csv'))
      if not cs: rows.append((m,v,t,0,0,'')); continue
      ns=[len(pd.read_csv(c,usecols=[0])) for c in cs]
      rows.append((m,v,t,len(cs),ns[0],'/'.join(map(str,ns))))
d=pd.DataFrame(rows,columns=['model','ver','topic','runs','n','ns'])
print(d.pivot_table(index=['model','ver'],columns='topic',values='ns',aggfunc='first').to_string())
