import re,glob,json,collections
import pandas as pd, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
MU='data/original_outputs/Task1/Task1_Evaluation_Score'
SKIP={2,18,21,29,33,37,44,51,65,66,69,84,85,93,104,111,116,119,122,135,141,142,143,145,146,149,153,154,156,158,161,167,168,169,171,172,184,185,189,194,195,210,213,218,221,224,226,227,228,245,250,253,255,258,261,265,269,276,280,283,289,290,292,293,295,310,325,329,331,337,340,341,359,372,382,386,395,400,403,405,406,408,415,418,446,452,476,479,485,495,511,514,524,525,539,542,556,572,574,578,580,582,589,590,594,595,596,599,600,606,607,610,614,615,618,620,633,639,656,664,665,677,681,682,689,693,694,705,706,707,715,717,719,721,733,737,738,740,741,749,751,760,761,762,771,772,773,774,775,778,779}
SKIP=SKIP|{121}  # review 121: no meaningful text (broken values); excluded everywhere
TOPICS10=['Room','Staff','Location','Food','Price','Facility','Check-in','Check-out','Taxi-issue','Booking-issue']
TOPICS11=TOPICS10+['Off']
def s(x): 
    x='' if pd.isna(x) else str(x).strip()
    return '' if x.lower()=='nan' else x
# ---- gold from Mu's own eval files (check consistency across several files)
def gold_from(kind,col):
    G=None
    for f in sorted(glob.glob(f'{MU}/Task1_{kind}_evaluation/*/*/*.csv'))[:6]:
        d=pd.read_csv(f); d['ID']=d['ID'].astype(float).astype(int)
        g={(r.ID,r.Topics):s(getattr(r,col)) for r in d.itertuples() if (s(getattr(r,col)) if col=='NegPos_answer' else s(r.Text_answer))}
        if G is None: G=g
        else: assert g==G,(f,len(g),len(G))
    return G
GT_TOPIC=gold_from('topic','Text_answer')
GT_SPAN=gold_from('cosine','Text_answer')
GT_SENT=gold_from('sentiment','NegPos_answer')
print('gold pairs topic',len(GT_TOPIC),'span',len(GT_SPAN),'sent',len(GT_SENT),'ids',len({k[0] for k in GT_TOPIC}))
def cos(a,b):
    a,b=a.strip(),b.strip()
    if not a or not b: return 0.0
    v=TfidfVectorizer().fit([a,b]); t=v.transform([a,b]); return float(cosine_similarity(t[0],t[1])[0,0])
def prf(tp,fp,fn):
    p=tp/(tp+fp) if tp+fp else 0; r=tp/(tp+fn) if tp+fn else 0; return 2*p*r/(p+r) if p+r else 0
# per-ID matrices for bootstrap: returns dict id->[tp,fp,fn]
def score_topic(pred):  # pred: set of (id,topic) with output
    ids={k[0] for k in GT_TOPIC}|{k[0] for k in pred}
    d=collections.defaultdict(lambda:[0,0,0])
    for i in ids:
        for t in TOPICS11:
            a=(i,t) in GT_TOPIC; o=(i,t) in pred
            if a and o: d[i][0]+=1
            elif o: d[i][1]+=1
            elif a: d[i][2]+=1
    return d
def score_span(pred):  # pred: dict (id,topic)->joined text (non-Off)
    ids={k[0] for k in GT_SPAN}|{k[0] for k in pred}
    d=collections.defaultdict(lambda:[0,0,0])
    for i in ids:
        for t in TOPICS10:
            a=GT_SPAN.get((i,t),''); o=pred.get((i,t),'')
            if a and o:
                if cos(a,o)>=0.7: d[i][0]+=1
                else: d[i][2]+=1
            elif a: d[i][2]+=1
            elif o: d[i][1]+=1
    return d
def score_sent(pred):  # pred: dict (id,topic)->label
    ids={k[0] for k in GT_SENT}|{k[0] for k in pred}
    d=collections.defaultdict(lambda:[0,0,0])
    for i in ids:
        for t in TOPICS10:
            a=GT_SENT.get((i,t),'').lower(); o=pred.get((i,t),'').lower()
            if a and o and a==o: d[i][0]+=1
            elif a: d[i][2]+=1
            elif o: d[i][1]+=1
    return d
def total(d): 
    S=np.array(list(d.values())).sum(0); return prf(*S)
