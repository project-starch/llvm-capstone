#!/usr/bin/env python3
"""sppar.py PCLIB_DIR LLVM_BIN PC_TXT ELF: executed instructions by class from a mixpc profile, decoded with llvm-objdump of ELF.
Classes: stc/ldc with sp base, all stc/ldc, fsd/fld with sp base, auipc, call (jal/jalr with rd=ra), per named function.
Every executed address must decode (mismatch count printed, must be 0). Exits 1 on no data."""
import sys, re, subprocess, collections, bisect
sys.path.insert(0, sys.argv[1])   # the directory of hot-text-order's pcfunc_lib.py (mixpc profile reader)
from pcfunc_lib import load_pc, elf, find_base, word_at
L = sys.argv[2].rstrip('/') + '/'
pc, path = sys.argv[3], sys.argv[4]
rows, inn = load_pc(pc)
e = elf(path); base = find_base(rows, e)
dis = {}
for l in subprocess.run([L + 'llvm-objdump', '-d', '--no-show-raw-insn', path], capture_output=True, text=True).stdout.splitlines():
    m = re.match(r'\s*([0-9a-f]+):\s+(\S+)\s*(.*)', l)
    if m: dis[int(m[1], 16)] = (m[2], m[3])
syms = e[2]; addrs = [s[0] for s in syms]
c = collections.Counter(); fn = collections.Counter(); bad = 0
FN = ('bitmap_elt_ior', 'bitmap_element_allocate', 'bitmap_copy', 'bitmap_set_bit', 'bitmap_elt_insert_after')
for va, sz, w, n in rows:
    a = va - base
    if a not in dis:
        if word_at(e, a, sz) is None: continue   # outside this ELF (kernel, ld.so)
        bad += 1; continue
    mn, ops = dis[a]
    c['exec'] += n
    sp = ops.endswith('(sp)') or ops.endswith('(csp)')
    if mn in ('stc', 'ldc'):
        c[mn] += n
        if sp: c[mn + '.sp'] += n
    if mn in ('fsd', 'fld', 'c.fsdsp', 'c.fldsp') and (sp or 'sp' in mn): c[mn.replace('c.', '').replace('sp', '') + '.sp'] += n
    if mn == 'auipc': c['auipc'] += n
    if mn in ('jal', 'jalr', 'c.jal', 'c.jalr'): c['call'] += n   # j/jr/ret are the non-linking forms
    i = bisect.bisect_right(addrs, a) - 1
    f = syms[i][1] if i >= 0 else '?'
    if f in FN: fn[f] += n
print(f'IN {inn:,} base {base:#x} mismatches {bad}')
for k in ('exec', 'stc', 'ldc', 'stc.sp', 'ldc.sp', 'fsd.sp', 'fld.sp', 'auipc', 'call'): print(f'{k:8} {c[k]:>15,}')
for f in FN: print(f'fn {f:26} {fn[f]:>13,}')
if bad: sys.exit(1)
