#!/usr/bin/env python3
"""Theorem 5.2 as a program: sceptical acceptance with certificate, for symmetric,
polarity-respecting labels. Reads a <name>.set.aba file.  usage: linear.py FILE CLAIM"""
import sys
f, h = sys.argv[1], int(sys.argv[2]); A = set(); C = []; claim = []; ev = {}
for l in open(f):
    t = l.split()
    if t[0] == 'a': A.add(int(t[1]))
    elif t[0] == 'c': C.append((int(t[1]), int(t[2])))
    elif t[0] == 'r':
        x, b = int(t[1]), [int(y) for y in t[2:]]
        if x == h: claim.append(b)
        elif len(b) == 1: ev[x] = b[0]          # evidential rule p <- alpha_p
att = {}
for x, c in C:
    if c in ev: att.setdefault(x, ev[c])         # one attacker is enough for the certificate
cert = []
for b in claim:
    bad = next((x for x in b if x in A and x in att), None)
    if bad is None: print('YES'); break
    cert.append((bad, att[bad]))
else:
    print('NO'); print('certificate', *cert)
