exec(open('mustyle.py').read())
D='data/raw/t1csv'
rng=np.random.default_rng(0); NB=2000
def boot(ds):
    ids=sorted(set().union(*[d.keys() for d in ds]))
    M=np.array([[d.get(i,[0,0,0]) for i in ids] for d in ds],float)
    def f(S):
        tp,fp,fn=S[...,0],S[...,1],S[...,2]; p=tp/np.maximum(tp+fp,1e-12); r=tp/np.maximum(tp+fn,1e-12); return np.where(p+r>0,2*p*r/np.maximum(p+r,1e-12),0)
    pt=f(M.sum(1)); idx=rng.integers(0,len(ids),(NB,len(ids))); cnt=np.stack([np.bincount(x,minlength=len(ids)) for x in idx])
    bf=f(np.einsum('bi,rik->brk',cnt,M)).mean(1)
    return dict(mean=float(pt.mean()),runs=[round(float(x),4) for x in pt],sd=float(pt.std(ddof=1)),lo=float(np.percentile(bf,2.5)),hi=float(np.percentile(bf,97.5)))
def load(path):
    d=pd.read_csv(path); d=d[~d['Review ID'].isin(SKIP)].dropna(subset=['Review ID']); d['Review ID']=d['Review ID'].astype(int); d=d[d['Review ID']<=785]
    if 'Topic' in d: d['Topic']=d['Topic'].map(lambda t: re.sub(r'\d+$','',str(t)).strip())
    return d
usable=lambda t: not str(t).startswith('(')
def per_run(d):
    return [g for _,g in sorted(d.groupby('Run'))]
def topic_from_rows(g):  # Mu: topic present if joined text non-empty
    return {(r['Review ID'],r['Topic']) for _,r in g.iterrows() if s(r['Text Span'])}
def topic_from_list(g):
    out=set()
    for _,r in g.iterrows():
        for t in str(r['Topics Present']).split(','):
            t=t.strip()
            if t and t.lower()!='nan' and usable(t): out.add((r['Review ID'],t))
    return out
def span_from_rows(g):
    sp=collections.defaultdict(list)
    for _,r in g.iterrows():
        if r['Topic']=='Off': continue
        x=s(r['Text Span'])
        if x: sp[(r['Review ID'],r['Topic'])].append(x)
    return {k:', '.join(v) for k,v in sp.items()}
def sent_from_rows(g):
    se={}
    for _,r in g.iterrows():
        if r['Topic']=='Off': continue
        lab=s(r['Sentiment'])
        if lab and (r['Review ID'],r['Topic']) not in se: se[(r['Review ID'],r['Topic'])]=lab
    return se
def answered(g): return {i for i,t in zip(g['Review ID'],g['Topic' if 'Topic' in g else 'Topics Present']) if usable(t) and s(t)}
res={}
for m in ['llama4_scout','llama3.2']:
    comb=load(f'{D}/{m}/modular/combined/task1_{m}_extended11_combined_run2.csv')
    s11=load(f'{D}/{m}/modular/subtask1_1/task1_{m}_extended11_subtask1_1_run2.csv')
    s12=load(f'{D}/{m}/modular/subtask1_2/task1_{m}_extended11_subtask1_2_run2.csv')
    s13=load(f'{D}/{m}/modular/subtask1_3/task1_{m}_extended11_subtask1_3.csv')
    R=per_run(comb)
    r={'combined':dict(topic=boot([score_topic(topic_from_rows(g)) for g in R]),span=boot([score_span(span_from_rows(g)) for g in R]),sent=boot([score_sent(sent_from_rows(g)) for g in R]),answered=[len(answered(g)) for g in R]),
       'separate':dict(topic=boot([score_topic(topic_from_list(g)) for g in per_run(s11)]),span=boot([score_span(span_from_rows(g)) for g in per_run(s12)]),sent=boot([score_sent(sent_from_rows(g)) for g in per_run(s13)]),
                       answered=[[len(answered(g)) for g in per_run(x)] for x in (s11,s12,s13)])}
    res[m]=r
    for c,v in r.items():
        print(m,c,'topic %.4f span %.4f sent %.4f'%(v['topic']['mean'],v['span']['mean'],v['sent']['mean']),'answered',v['answered'])
        for k in ['topic','span','sent']: print('   ',k,v[k]['runs'],'CI [%.3f,%.3f] sd %.4f'%(v[k]['lo'],v[k]['hi'],v[k]['sd']))
json.dump(res,open('csv_mustyle.json','w'),indent=1)
