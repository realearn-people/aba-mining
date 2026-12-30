import re,glob,json,sys,os
SKIP={2,18,21,29,33,37,44,51,65,66,69,84,85,93,104,111,116,119,122,135,141,142,143,145,146,149,153,154,156,158,161,167,168,169,171,172,184,185,189,194,195,210,213,218,221,224,226,227,228,245,250,253,255,258,261,265,269,276,280,283,289,290,292,293,295,310,325,329,331,337,340,341,359,372,382,386,395,400,403,405,406,408,415,418,446,452,476,479,485,495,511,514,524,525,539,542,556,572,574,578,580,582,589,590,594,595,596,599,600,606,607,610,614,615,618,620,633,639,656,664,665,677,681,682,689,693,694,705,706,707,715,717,719,721,733,737,738,740,741,749,751,760,761,762,771,772,773,774,775,778,779}
assert len(SKIP)==151
SKIP=SKIP|{121}  # review 121: no meaningful text (broken values); excluded everywhere
B='data/raw/t1'
def runs(path):
    t=open(path,encoding='utf-8').read()
    parts=re.split(r'^RUN (\d+)\s*$',t,flags=re.M)
    return [parts[i+1] for i in range(1,len(parts),2)]
def prf(tp,fp,fn):
    p=tp/(tp+fp) if tp+fp else 0; r=tp/(tp+fn) if tp+fn else 0
    return 2*p*r/(p+r) if p+r else 0
def topic(path,skip):
    out=[]
    for r in runs(path):
        c={'TP':0,'FP':0,'FN':0,'TN':0}; ids=set()
        for blk in re.split(r'^─+\s*$',r,flags=re.M):
            m=re.search(r'Review ID : (\d+)',blk)
            if not m: continue
            i=int(m.group(1))
            if i in skip: continue
            ids.add(i)
            for k in re.findall(r'→ (TP|FP|FN|TN)',blk): c[k]+=1
        out.append((prf(c['TP'],c['FP'],c['FN']),len(ids)))
    return out
def content(path,skip,method='TF-IDF'):
    out=[]
    for r in runs(path):
        n=p=0; ids=set()
        for blk in re.split(r'^─+\s*$',r,flags=re.M):
            m=re.search(r'^ID=(\d+)\s+Topic=',blk,re.M)
            if not m: continue
            i=int(m.group(1))
            if i in skip: continue
            mm=re.search(r'^\s*'+re.escape(method)+r'\s*:\s*(PASS|FAIL)',blk,re.M)
            n+=1; p+=bool(mm and mm.group(1)=='PASS'); ids.add(i)
        out.append((p/n,len(ids),n))
    return out
def sentiment(path,skip):
    out=[]
    for r in runs(path):
        c={'TP':0,'FP':0,'FN':0,'TN':0}; ids=set(); n=0
        for blk in re.split(r'^─+\s*$',r,flags=re.M):
            m=re.search(r'^ID=(\d+)\s+Topic=',blk,re.M)
            if not m or 'skipped' in blk: continue
            i=int(m.group(1))
            if i in skip: continue
            ks=re.findall(r'→ (TP|FP|FN|TN)',blk)
            if not ks: continue
            n+=1; ids.add(i)
            for k in ks: c[k]+=1
        out.append((prf(c['TP'],c['FP'],c['FN']),len(ids),n))
    return out
res={}
for model in ['llama3.2','llama4_scout']:
  for fv in ['run1','run2']:
    for skipname,skip in [('all',set()),('consistent',SKIP)]:
      d={}
      d['comb_topic']=topic(f'{B}/topic/{model}/modular/combined/{model}_combined_{fv}_workings.txt',skip)
      d['comb_span']=content(f'{B}/content/{model}/modular/combined/{model}_combined_{fv}_workings.txt',skip)
      d['comb_sent']=sentiment(f'{B}/sentiment/{model}/modular/combined/{model}_combined_{fv}_workings.txt',skip)
      d['sep_topic']=topic(f'{B}/topic/{model}/modular/subtask1_1/{model}_subtask1_1_{fv}_workings.txt',skip)
      d['sep_span']=content(f'{B}/content/{model}/modular/subtask1_2/{model}_subtask1_2_{fv}_workings.txt',skip)
      res[f'{model}|{fv}|{skipname}']=d
      print(model,fv,skipname, {k:(round(sum(x[0] for x in v)/len(v),4),[x[1] for x in v]) for k,v in d.items()})
json.dump(res,open('./t1.json','w'),indent=1)
