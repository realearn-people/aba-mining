import re,glob,json,numpy as np
exec(open('./t1.py').read().split('res={}')[0])
def perrev_topic(path):
    out=[]
    for r in runs(path):
        d={}
        for blk in re.split(r'^─+\s*$',r,flags=re.M):
            m=re.search(r'Review ID : (\d+)',blk)
            if not m: continue
            c=d.setdefault(int(m.group(1)),[0,0,0])
            for k in re.findall(r'→ (TP|FP|FN|TN)',blk):
                if k!='TN': c[['TP','FP','FN'].index(k)]+=1
        out.append(d)
    return out,'prf'
def perrev_sent(path):
    out=[]
    for r in runs(path):
        d={}
        for blk in re.split(r'^─+\s*$',r,flags=re.M):
            m=re.search(r'^ID=(\d+)\s+Topic=',blk,re.M)
            if not m or 'skipped' in blk: continue
            ks=re.findall(r'→ (TP|FP|FN|TN)',blk)
            if not ks: continue
            c=d.setdefault(int(m.group(1)),[0,0,0])
            for k in ks:
                if k!='TN': c[['TP','FP','FN'].index(k)]+=1
        out.append(d)
    return out,'prf'
def perrev_span(path,method='TF-IDF'):
    out=[]
    for r in runs(path):
        d={}
        for blk in re.split(r'^─+\s*$',r,flags=re.M):
            m=re.search(r'^ID=(\d+)\s+Topic=',blk,re.M)
            if not m: continue
            mm=re.search(r'^\s*'+re.escape(method)+r'\s*:\s*(PASS|FAIL)',blk,re.M)
            c=d.setdefault(int(m.group(1)),[0,0,0]); c[0]+=bool(mm and mm.group(1)=='PASS'); c[1]+=1
        out.append(d)
    return out,'acc'
def perrev_body(paths):
    out=[]
    for p in paths:
        t=open(p,encoding='utf-8').read(); t=t[t.index('BODY/CONT TOKEN MATCHING'):]
        d={}
        for m in re.finditer(r'^ID=(\d+)\s+Topic=(\S+).*?=> instance TP=(\d+) FP=(\d+) FN=(\d+)',t,re.M|re.S):
            c=d.setdefault(int(m.group(1)),[0,0,0])
            for j in range(3): c[j]+=int(m.group(3+j))
        out.append(d)
    return out,'prf'
rng=np.random.default_rng(0); NB=2000
def score(S,kind):
    if kind=='prf':
        tp,fp,fn=S[...,0],S[...,1],S[...,2]
        p=tp/np.maximum(tp+fp,1e-12); r=tp/np.maximum(tp+fn,1e-12)
        return np.where(p+r>0,2*p*r/np.maximum(p+r,1e-12),0)
    return S[...,0]/S[...,1]
def analyse(rs,kind,skip):
    ids=sorted(set().union(*[r.keys() for r in rs])-skip)
    M=np.array([[r.get(i,[0,0,0]) for i in ids] for r in rs],dtype=float)
    pt=score(M.sum(1),kind)
    idx=rng.integers(0,len(ids),(NB,len(ids))); cnt=np.stack([np.bincount(x,minlength=len(ids)) for x in idx])
    bf=score(np.einsum('bi,rik->brk',cnt,M),kind).mean(1)
    return dict(mean=float(pt.mean()),runs=[float(x) for x in pt],sd=float(pt.std(ddof=1)),lo=float(np.percentile(bf,2.5)),hi=float(np.percentile(bf,97.5)),n=len(ids))
out={}
T1='data/raw/t1'
for model in ['llama3.2','llama4_scout']:
    fv='run2'
    cfg={'comb_topic':perrev_topic(f'{T1}/topic/{model}/modular/combined/{model}_combined_{fv}_workings.txt'),
         'comb_span':perrev_span(f'{T1}/content/{model}/modular/combined/{model}_combined_{fv}_workings.txt'),
         'comb_sent':perrev_sent(f'{T1}/sentiment/{model}/modular/combined/{model}_combined_{fv}_workings.txt'),
         'sep_topic':perrev_topic(f'{T1}/topic/{model}/modular/subtask1_1/{model}_subtask1_1_{fv}_workings.txt'),
         'sep_span':perrev_span(f'{T1}/content/{model}/modular/subtask1_2/{model}_subtask1_2_{fv}_workings.txt')}
    for k,(rs,kind) in cfg.items():
        for sk,skip in [('all',set()),('cons',SKIP)]:
            a=analyse(rs,kind,skip); out[f'T5|{model}|{k}|{sk}']=a
            print(f'T5 {model:12s} {k:10s} {sk:4s} {a["mean"]:.4f} sd {a["sd"]:.4f} CI [{a["lo"]:.3f},{a["hi"]:.3f}] n{a["n"]}')
T2='data/raw/t2/task2/gt'
for model in ['gemma4_31b','qwen3.8_27b','llama3.3_70b','llama3.2','llama4_scout']:
    for v in range(1,7):
        rs,kind=perrev_body(sorted(glob.glob(f'{T2}/{model}/version{v}/*_run[123]_gt_workings.txt')))
        for sk,skip in [('all',set()),('cons',SKIP)]:
            a=analyse(rs,kind,skip); out[f'T7|{model}|v{v}|{sk}']=a
            print(f'T7 {model:12s} v{v} {sk:4s} {a["mean"]:.4f} sd {a["sd"]:.4f} CI [{a["lo"]:.3f},{a["hi"]:.3f}] n{a["n"]}')
json.dump(out,open('boot57.json','w'),indent=1)
