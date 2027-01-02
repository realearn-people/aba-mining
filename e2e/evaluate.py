#!/usr/bin/env python3
"""Reproduce the Task 3 and end-to-end results (T3 prompt families, label repairs for the open models, and the main-study models end to end).

    pip install numpy pandas
    python3 e2e/evaluate.py families     # F1 on G1 per topic, and end-to-end F1
    python3 e2e/evaluate.py repairs      # label repairs, Gemma 4 and Qwen 3.8
    python3 e2e/evaluate.py main-study   # main-study models, end to end (four topics)

Framework: one assumption per support. "Yes" on (assumption of s, proposition t) is an attack t -> s.
G1 = positive assumption, negative proposition; G2 = the reverse; G3/G4 = same polarity.
Rules (T1/T2) are held at gold. A rule is accepted iff all its assumptions are in the grounded extension.
Repairs: polarity filter (drop same-polarity Yes labels), then symmetric closure by union or intersection.
"E2E raw" uses all labels unrepaired. Labels between a support and itself are dropped, as contraries
are defined only between distinct supports.
"Mirrored" uses the G1 labels in both directions, as in the gold annotation.
"""
import collections, csv, os, re, sys
import numpy as np, pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
TOPICS = ['check-in', 'check-out', 'price', 'staff', 'facility']
strip = lambda s: re.sub(r'^(no_evident_not_|have_evident_)', '', str(s).strip())


def load():
    rules, gold = collections.defaultdict(list), {}
    for r in csv.DictReader(open(f'{DATA}/rules.csv')):
        rules[r['topic'].lower()].append((r['claim'], tuple(r['supports'].split(';'))))
    for t in TOPICS:
        gold[t] = {(r['assumption_support'], r['proposition']): r['gold'] for r in csv.DictReader(open(f'{DATA}/t3_gold_{t}.csv')) if r['gold'] in ('Yes', 'No')}
    return rules, gold


def accepted(rules, E):
    att = collections.defaultdict(set)
    for a, bs in E.items():
        for b in bs: att[b].add(a)
    nodes = {s for _, b in rules for s in b} | set(E) | set(att); IN, OUT, ch = set(), set(), True
    while ch:
        ch = False
        for n in nodes - IN - OUT:
            if att[n] <= OUT: IN.add(n); ch = True
        for n in list(IN):
            new = E.get(n, set()) - OUT
            if new: OUT |= new; ch = True
    return np.array([all(s in IN for s in b) for _, b in rules])


def edges(labels, mode, rules):
    pol = {}
    for h, b in rules:
        for s in b: pol.setdefault(s, h[:3] if h[:3] in ('goo', 'bad') else None)
    if mode in ('union', 'intersection'):
        labels = [(a, b, g) for a, b, g in labels if g in ('G1', 'G2') and not (pol.get(a) and pol.get(a) == pol.get(b))]
    if mode == 'mirror': labels = [l for l in labels if l[2] == 'G1']
    D = {(a, b) for a, b, _ in labels}; E = collections.defaultdict(set)
    for a, b in D:
        if mode == 'raw':
            if a != b: E[a].add(b)
        elif mode == 'intersection':
            if (b, a) in D: E[a].add(b)
        else: E[a].add(b); E[b].add(a)
    return E


def f1(g, m): return 2 * (g & m).sum() / (g.sum() + m.sum()) if (g & m).any() else 0.0


def study(D, rules, gold, topics, modes):
    g = np.concatenate([accepted(rules[t], edges([(b, a, 'G1') for (a, b), v in gold[t].items() if v == 'Yes'], 'mirror', rules[t])) for t in topics])
    D = D[D.topic.isin(topics)].assign(yes=lambda x: x.answer.str.lower().str.startswith('yes')); out = []
    for (m, p), X in D.groupby(['model', 'prompt']):
        res = collections.defaultdict(list); same = X[X.group.isin(['G3', 'G4'])]
        g1 = X[X.group == 'G1']; rest = X[X.group != 'G1']; have = rest.groupby(['topic', 'group']).run.unique().to_dict()
        def lab(d, t): return [(strip(b), strip(a), gr) for a, b, gr in zip(d.phrase_a, d.phrase_b, d.group)
                               if gr in ('G3', 'G4') or ((strip(a), strip(b)) if gr == 'G1' else (strip(b), strip(a))) in gold[t]]
        if g1.groupby('run').topic.nunique().max() < len(topics): continue   # G1 not complete
        for r in sorted(g1.run.unique()):
            L, base = {}, {t: [] for t in topics}
            for (t, gr), rr in have.items():          # G2-G4 of the same run if it exists, else the first run
                k = r if r in rr else min(rr); base[t] += lab(rest[rest.yes & (rest.topic == t) & (rest.group == gr) & (rest.run == k)], t)
            for t in topics:
                d = g1[(g1.topic == t) & (g1.run == r)]; L[t] = lab(d[d.yes], t) + base[t]
                q = [gold[t].get((strip(a), strip(b))) for a, b in zip(d.phrase_a, d.phrase_b)]; ok = d.answer.str.lower().isin(['yes', 'no'])
                tp = sum(x == 'Yes' and y for x, y in zip(q, d.yes)); fp = sum(x == 'No' and y for x, y in zip(q, d.yes)); fn = sum(x == 'Yes' and not y and o for x, y, o in zip(q, d.yes, ok))
                res[t].append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
            res['Avg'].append(np.mean([res[t][-1] for t in topics]))
            for mode in modes:
                if mode == 'mirror' or len(same): res['E2E ' + mode].append(f1(g, np.concatenate([accepted(rules[t], edges(L[t], mode, rules[t])) for t in topics])))
        row = {'model': m, 'prompt': p, **{k: round(float(np.mean(v)), 3) for k, v in res.items()}}
        if len(same): row['same-polarity Yes %'] = round(100 * float(same.yes.mean()), 1)
        out.append(row)
    print(f'rules {len(g)}, accepted by the gold framework {g.sum()}'); print(pd.DataFrame(out).to_string(index=False, na_rep='-'))


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else 'repairs'; rules, gold = load()
    rd = lambda n: pd.read_csv(f'{DATA}/{n}.tsv.gz', sep='\t', dtype={'answer': str}, keep_default_na=False)
    if what == 'main-study': return study(rd('t3_answers_main_study'), rules, gold, TOPICS[:4], ['mirror', 'raw', 'union', 'intersection'])
    D = rd('t3_answers_open_models')
    if what == 'families': return study(D[D.group == 'G1'], rules, gold, TOPICS, ['mirror'])
    D = D[((D.model == 'gemma4_31b') & (D.prompt == 'contrary_v6')) | ((D.model == 'qwen3.8_27b') & (D.prompt == 'contrary_v3'))]
    study(D, rules, gold, TOPICS, ['mirror', 'raw', 'union', 'intersection'])


if __name__ == '__main__': main()
