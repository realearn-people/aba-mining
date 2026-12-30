import re,glob,json,os
exec(open('./t1.py').read().split('def topic')[0].replace("B='data/raw/t1'",''))
B='data/raw/t2/task2/gt'
def body(path,skip):
    t=open(path,encoding='utf-8').read()
    i=t.index('BODY/CONT TOKEN MATCHING')
    t=t[i:]
    TP=FP=FN=0; ids=set(); n=0
    for m in re.finditer(r'^ID=(\d+)\s+Topic=(\S+).*?=> instance TP=(\d+) FP=(\d+) FN=(\d+)',t,re.M|re.S):
        rid=int(m.group(1))
        if rid in skip: continue
        n+=1; ids.add(rid); TP+=int(m.group(3)); FP+=int(m.group(4)); FN+=int(m.group(5))
    return prf(TP,FP,FN),len(ids),n
res={}
for d in sorted(glob.glob(B+'/*/version*')):
    model=d.split('/')[-2]; v=d.split('/')[-1].replace('version','v')
    fs=sorted(glob.glob(d+'/*_run[123]_gt_workings.txt'))
    row={}
    for sk,skip in [('all',set()),('consistent',SKIP)]:
        rs=[body(f,skip) for f in fs]
        row[sk]=rs
    res[f'{model}|{v}']=row
    m=lambda rs: round(sum(x[0] for x in rs)/len(rs),4) if rs else None
    print(f'{model:16s} {v} nfiles={len(fs)} all={m(row["all"])} cons={m(row["consistent"])} ids_all={[x[1] for x in row["all"]]} ids_cons={[x[1] for x in row["consistent"]]} inst={[x[2] for x in row["consistent"]]}')
json.dump(res,open('./t2.json','w'),indent=1)
