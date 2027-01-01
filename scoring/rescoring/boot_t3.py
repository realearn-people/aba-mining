import openpyxl,glob,numpy as np,json,os
root='data/original_outputs/Task3/Task3, Evaluation Score'
G={'Contrary(P)Body(N)':'G1','Contrary(N)Body(P)':'G2','Contrary(P)Body(P)':'G3','Contrary(N)Body(N)':'G4'}
W={'check-in':252,'check-out':8,'price':455,'staff':6256}
rng=np.random.default_rng(0);B=2000;out={}
def f1(c):  # c[...,0..3]=TP,FP,FN
    tp,fp,fn=c[...,0],c[...,1],c[...,2]
    d=2*tp+fp+fn; return np.where(d>0,2*tp/np.maximum(d,1e-9),0.0)
models=sorted(os.listdir(f'{root}/staff'))
for m in models:
  for shot in ['0shot','1shot']:
    cells={}
    for t in W:
      for fn_,g in G.items():
        f=f'{root}/{t}/{m}/{shot}/{fn_}.xlsx'
        if not os.path.exists(f): continue
        wb=openpyxl.load_workbook(f,read_only=True,data_only=True)
        runs=[]
        for s in ['Test 1','Test 2','Test 3']:
          if s not in wb.sheetnames: continue
          v=[r[3] for i,r in enumerate(wb[s].iter_rows(values_only=True)) if i and r[0] is not None]
          runs.append(np.array([[x=='TP',x=='FP',x=='FN'] for x in v],float))
        n=min(len(r) for r in runs); runs=np.stack([r[:n] for r in runs])  # runs x n x 3
        cells[(t,g)]=runs
    bs={}
    for k,R in cells.items():
      n=R.shape[1]; idx=rng.integers(0,n,(B,n)); cnt=np.stack([np.bincount(x,minlength=n) for x in idx])
      bs[k]=f1(np.einsum('bi,rik->brk',cnt,R)).mean(1); 
    pt={k:f1(R.sum(1)).mean() for k,R in cells.items()}
    cr=[k for k in cells if k[1] in('G1','G2')]; sm=[k for k in cells if k[1] in('G3','G4')]
    agg=lambda d,ks: np.mean([d[k] for k in ks],0)
    aggw=lambda d,ks: sum(W[k[0]]*d[k] for k in ks)/sum(W[k[0]] for k in ks)
    res=dict(cross=(agg(pt,cr),*np.percentile(agg(bs,cr),[2.5,97.5])),crossw=(aggw(pt,cr),*np.percentile(aggw(bs,cr),[2.5,97.5])),same=(agg(pt,sm),*np.percentile(agg(bs,sm),[2.5,97.5])) if sm else None,
             cells={f'{k[0]}|{k[1]}':(pt[k],*np.percentile(bs[k],[2.5,97.5])) for k in cells},
             runsd=max(float(np.std(f1(R),axis=0,ddof=1).max()) if False else float(np.std([f1(R[i].sum(0)) for i in range(R.shape[0])],ddof=1)) for R in cells.values()))
    out[f'{m}|{shot}']=res
    print(m,shot,'cross %.3f [%.3f,%.3f]'%res['cross'],'crossw %.3f [%.3f,%.3f]'%res['crossw'],'same %.3f [%.3f,%.3f]'%res['same'] if res['same'] else '', 'max run sd %.3f'%res['runsd'])
    hw=[(v[2]-v[1])/2 for k,v in res['cells'].items() if 'check-out' not in k]
    print('   per-cell CI half-width (excl. check-out) max %.3f; check-out cells:'%max(hw), {k:'%.2f [%.2f,%.2f]'%v for k,v in res['cells'].items() if 'check-out' in k and k.endswith(('G1','G2'))})
json.dump(out,open('./t3.json','w'),indent=1,default=float)

print('--- run sd of aggregates')
import itertools
