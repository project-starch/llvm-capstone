#!/usr/bin/env python3
"""fncmp.py OBJDUMP MATTR A B: per-function mnemonic sequences of two links of the same objects. Prints how many functions
are identical, which differ, and the totals of jal / auipc / jalr instructions in each, so a difference can be put down to
linker relaxation of calls. Exits 2 on no functions."""
import sys, re, subprocess, collections
od, mattr, a, b = sys.argv[1:]
FUNC = re.compile(r'^[0-9a-f]+ <(.+)>:$'); INSN = re.compile(r'^\s*[0-9a-f]+:\s+(\S+)')
def seqs(p):
    d = collections.defaultdict(list); f = None
    for l in subprocess.run([od, '-d', '--no-show-raw-insn', '--mattr=' + mattr, p], capture_output=True, text=True).stdout.splitlines():
        m = FUNC.match(l)
        if m:
            if not m[1].startswith(('.L', '$')): f = m[1]
            continue
        m = INSN.match(l)
        if m and f: d[f].append(m[1])
    return d
A, B = seqs(a), seqs(b)
if not A or not B: print('fncmp: no functions'); sys.exit(2)
same = sum(1 for f in A if A[f] == B.get(f)); diff = [f for f in A if f in B and A[f] != B[f]]
only = len(set(A) ^ set(B))
cnt = lambda D, op: sum(s.count(op) for s in D.values())
print(f'functions {len(A)} / {len(B)}; identical {same}; differing {len(diff)}; in one only {only}')
for op in ('jal', 'auipc', 'jalr', 'c.j', 'c.jal'):
    print(f'  {op}: {cnt(A, op)} -> {cnt(B, op)}')
for f in diff[:8]:
    print(f'  differs: {f} {len(A[f])} -> {len(B[f])}')
