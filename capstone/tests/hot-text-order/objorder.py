#!/usr/bin/env python3
"""objorder.py PC_IN ELF MAP ORDER_OUT: hot-text-order addendum 1's rule, whole objects by twin count.
MAP is lld's -Map of ELF's own link. Every executed instruction of PC_IN (mapped to ELF by the one load offset that makes
every executed word equal the ELF's) is credited to the input code section containing it, and so to that section's file
(an object, or an archive member). Files with a non-zero count are ordered by count descending, ties by name; each file's
code sections follow in their current address order, so a file stays whole and keeps its internal order. ORDER_OUT gets
one symbol per section: the first symbol lld lists in that section whose name is defined once in the map (a name defined
twice would pull another file's section along). Sections with no such symbol, and executions outside every input section,
are counted. Prints the totals and the span that the files holding 90 % / all of the executions occupy now and would
occupy in order. Exits 1 on no data, or on more than 1e-4 of the executions unmapped."""
import sys, re, bisect, collections
from pcfunc_lib import load_pc, elf, word_at, find_base
pc, elfp, mapp, outp = sys.argv[1:]
rows, inn = load_pc(pc); e = elf(elfp); base = find_base(rows, e)
LINE = re.compile(r'^\s*([0-9a-f]+)\s+[0-9a-f]+\s+([0-9a-f]+)\s+\d+(\s+)(.*)$')
secs = []; cur = None; outcol = None; defs = collections.Counter()
for l in open(mapp):
    m = LINE.match(l)
    if not m: continue
    va, sz, col, rest = int(m[1], 16), int(m[2], 16), m.start(4), m[4].rstrip()
    if outcol is None or col <= outcol:
        outcol = col if outcol is None else outcol; out = rest; cur = None; continue
    if ':(' in rest and col <= outcol + 8:
        f, s = rest.rsplit(':(', 1); s = s[:-1]
        cur = [va, sz, f.rsplit('/', 1)[-1], s, []] if out == '.text' and sz else None
        if cur: secs.append(cur)
        continue
    if cur is not None and not rest.startswith(('.L', '$')):
        cur[4].append(rest); defs[rest] += 1
if not secs: sys.exit('objorder: no .text input sections in the map')
secs.sort(); starts = [s[0] for s in secs]
cnt = collections.Counter(); fcnt = collections.Counter(); miss = bad = 0
for va, sz, w, n in rows:
    a = va - base
    if word_at(e, a, sz) != (w & (0xffff if sz == 2 else 0xffffffff)): bad += n; continue
    i = bisect.bisect_right(starts, a) - 1
    if i < 0 or a >= secs[i][0] + secs[i][1]: miss += n; continue
    cnt[i] += n; fcnt[secs[i][2]] += n
tot = sum(fcnt.values())
print(f'{pc}: IN {inn:,}; mapped to sections {tot:,}; word mismatch {bad:,}; outside every section {miss:,}')
if not tot or miss + bad > 1e-4 * inn: sys.exit('objorder: too much unmapped')
files = sorted(fcnt, key=lambda f: (-fcnt[f], f))
byfile = collections.defaultdict(list)
for i, s in enumerate(secs): byfile[s[2]].append(i)
out, nosym = [], 0
for f in files:
    for i in byfile[f]:
        u = [x for x in secs[i][4] if defs[x] == 1]
        if u: out.append(u[0])
        else: nosym += 1
open(outp, 'w').write('\n'.join(out) + '\n')
c = 0; marks = [0.9, 1.0]; k = 0; size = 0; lo = hi = None
for j, f in enumerate(files):
    c += fcnt[f]
    for i in byfile[f]:
        size += secs[i][1]; lo = secs[i][0] if lo is None else min(lo, secs[i][0]); hi = max(hi or 0, secs[i][0] + secs[i][1])
    while k < len(marks) and c >= marks[k] * tot - 0.5:
        print(f'  {marks[k]*100:.0f} %: {j+1} files, {size:,} B of code; now spread over {hi-lo:,} B'); k += 1
print(f'files executed {len(files)} of {len(byfile)}; order lines {len(out)}; executed files\' sections with no unique symbol {nosym}')
