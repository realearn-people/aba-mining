#!/usr/bin/env python3
"""Time sceptical acceptance under preferred semantics (DS-PR) of every claim of every framework.
usage: bench.py CONFIG.json OUT.csv   (CONFIG: {"solver": {"cmd": [... "{f}" "{q}"], "variant": "set|single"}})"""
import csv, json, os, statistics, subprocess, sys, time
cfg = json.load(open(sys.argv[1])); here = os.path.dirname(os.path.abspath(__file__)); meta = json.load(open(f'{here}/aba/meta.json'))
REP, TMO = int(os.environ.get('REP', 5)), float(os.environ.get('TMO', 120)); w = csv.writer(open(sys.argv[2], 'w'))
w.writerow('framework claim solver answer median_s min_s max_s'.split())
for name, m in meta.items():
    for h, q in m['queries'].items():
        for s, c in cfg.items():
            if s == 'linear' and name.endswith('_raw'): continue     # Theorem 5.2 does not apply
            cmd = [x.format(f=f"{here}/aba/{name}.{c['variant']}.aba", q=q) for x in c['cmd']]; ts, ans = [], '?'
            for _ in range(REP):
                t = time.perf_counter()
                try: r = subprocess.run(cmd, capture_output=True, text=True, timeout=TMO)
                except subprocess.TimeoutExpired: ans = 'TIMEOUT'; ts.append(TMO); break
                ts.append(time.perf_counter() - t); L = [x.strip() for x in r.stdout.split('\n') if x.strip()]
                ans = next((x for x in L if x in ('YES', 'NO')), 'ERR:' + (r.stderr.strip()[-120:] or r.stdout[-80:]))
            w.writerow([name, h, s, ans, f'{statistics.median(ts):.4f}', f'{min(ts):.4f}', f'{max(ts):.4f}'])
