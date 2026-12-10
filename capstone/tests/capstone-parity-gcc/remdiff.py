#!/usr/bin/env python3
"""remdiff.py DIR_A DIR_B: compare inline decisions (callee, caller, inlined?) between two remark dirs (one .txt per
object, clang -pass-remarks(-missed)=inline). Costs are dropped. Reports callers whose decisions differ. Exits 1 on no data."""
import sys, os, re, collections
R = re.compile(r"remark: '([^']+)' (inlined into|not inlined into|will not be inlined into) '([^']+)'")
def load(d):
    s = collections.Counter(); files = 0
    for f in sorted(os.listdir(d)):
        if not os.path.isfile(os.path.join(d, f)): continue
        files += 1
        for l in open(os.path.join(d, f), errors='replace'):
            m = R.search(l)
            if m: s[(f, m[3], m[1], m[2] == 'inlined into')] += 1
    return s, files
a, fa = load(sys.argv[1]); b, fb = load(sys.argv[2])
if not a or not b: sys.exit(f'remdiff: no remarks ({sum(a.values())}, {sum(b.values())})')
print(f'files {fa} {fb}; remarks {sum(a.values()):,} {sum(b.values()):,}; inlined {sum(v for k,v in a.items() if k[3]):,} {sum(v for k,v in b.items() if k[3]):,}')
callers = collections.defaultdict(lambda: [collections.Counter(), collections.Counter()])
for k, v in a.items(): callers[(k[0], k[1])][0][(k[2], k[3])] += v
for k, v in b.items(): callers[(k[0], k[1])][1][(k[2], k[3])] += v
diff = {c: x for c, x in callers.items() if x[0] != x[1]}
print(f'callers {len(callers):,}; callers whose decisions differ {len(diff):,}')
newly = collections.Counter(); lost = collections.Counter()
for c, (x, y) in diff.items():
    for (callee, ok), v in (y - x).items():
        if ok: newly[callee] += v
    for (callee, ok), v in (x - y).items():
        if ok: lost[callee] += v
print('callees newly inlined (B over A), top 15:', ', '.join(f'{k} {v}' for k, v in newly.most_common(15)))
print('callees no longer inlined, top 15:', ', '.join(f'{k} {v}' for k, v in lost.most_common(15)))
for c in [x for x in diff if x[1] in ('bitmap_copy', 'bitmap_elt_insert_after', 'bitmap_set_bit', 'bitmap_set_range')]:
    print('  ', c, 'bitmap_element_allocate inlined:', diff[c][1][('bitmap_element_allocate', True)] > 0)
