#!/usr/bin/env python3
"""ICCMA .aba -> MS-DIS facts. usage: to_lp.py IN.aba OUT.lp"""
import sys
o, n = [], 0
for l in open(sys.argv[1]):
    t = l.split()
    if t[0] == 'a': o.append(f'assumption(x{t[1]}).')
    elif t[0] == 'c': o.append(f'contrary(x{t[1]},x{t[2]}).')
    elif t[0] == 'r':
        n += 1; o.append(f'head(r{n},x{t[1]}).'); o += [f'body(r{n},x{b}).' for b in t[2:]]
open(sys.argv[2], 'w').write('\n'.join(o) + '\n')
