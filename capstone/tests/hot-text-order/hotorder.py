#!/usr/bin/env python3
"""hotorder.py PC_IN ELF ORDER_OUT [OTHER_ELF]: the hot-text order of placement-policy's one rule, from an arm's own twin
profile. Every executed instruction of PC_IN is mapped to ELF (the one load offset that makes every executed word equal
the ELF's; rows whose word is not the ELF's are left out and counted, and with OTHER_ELF rows that are that program's are
named as such) and credited to the function containing it. ORDER_OUT lists the functions with a non-zero count, by
count descending, ties by name: one symbol per line, for lld --symbol-ordering-file. Prints the coverage: how many
functions and bytes hold 90 / 99 / 99.9 / 100 % of the executed instructions, and the span they occupy now.
Exits 1 on no data or on more than 1e-4 of the executions left out."""
import sys, bisect, collections
from pcfunc_lib import load_pc, elf, word_at, find_base
rows, inn = load_pc(sys.argv[1]); e = elf(sys.argv[2]); other = elf(sys.argv[4]) if len(sys.argv) > 4 else None
base = find_base(rows, e)
syms = e[2]; addrs = [s[0] for s in syms]
size = {}
for i, (a, n) in enumerate(syms):
    size.setdefault(n, (a, (syms[i + 1][0] if i + 1 < len(syms) else a) - a))
fn = collections.Counter(); bad = badn = oth = 0
for va, sz, w, n in rows:
    a = va - base; W = w & (0xffff if sz == 2 else 0xffffffff)
    if word_at(e, a, sz) != W:
        bad += 1; badn += n
        if other and word_at(other, va, sz) == W: oth += n
        continue
    i = bisect.bisect_right(addrs, a) - 1
    if i < 0: sys.exit(f'hotorder: executed address {a:#x} below every symbol')
    fn[syms[i][1]] += n
tot = sum(fn.values())
if not tot: sys.exit('hotorder: no executions mapped')
print(f'{sys.argv[1]}: IN {inn:,}; load offset {base:#x}; mapped {tot:,}; left out {badn:,} in {bad} rows'
      + (f' ({oth:,} of them OTHER_ELF\'s)' if other else ''))
if badn - oth > 1e-4 * inn: sys.exit('hotorder: too much left out')
order = sorted(fn, key=lambda f: (-fn[f], f))
open(sys.argv[3], 'w').write('\n'.join(order) + '\n')
c = 0; nb = 0; lo = hi = None; marks = [0.9, 0.99, 0.999, 1.0]; k = 0
for j, f in enumerate(order):
    c += fn[f]; a, s = size[f]; nb += s; lo = a if lo is None else min(lo, a); hi = a + s if hi is None else max(hi, a + s)
    while k < len(marks) and c >= marks[k] * tot - 0.5:
        print(f'  {marks[k]*100:5.1f} %: {j+1} functions, {nb:,} B of code, now spread over {hi-lo:,} B'); k += 1
