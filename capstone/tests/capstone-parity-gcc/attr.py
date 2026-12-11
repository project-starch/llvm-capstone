#!/usr/bin/env python3
"""attr.py PCLIB_DIR PC_TXT ELF [OTHER_ELF]: executed instructions attributed to ELF from a mixpcw profile: every slot whose
bytes equal ELF's at (address - load offset). With OTHER_ELF (EXEC at its link addresses), matched slots whose bytes also
equal OTHER_ELF's at that address are ambiguous, and the unmatched are split into OTHER_ELF-only and neither.
PCLIB_DIR is the directory of the mixpc profile reader (pcfunc_lib.py). Exits 1 on no data or no consistent load offset."""
import sys
sys.path.insert(0, sys.argv[1])
from pcfunc_lib import load_pc, elf, find_base, word_at
rows, inn = load_pc(sys.argv[2]); e = elf(sys.argv[3]); o = elf(sys.argv[4]) if len(sys.argv) > 4 else None
base = find_base(rows, e)
m = u = amb = oo = 0; nm = nu = 0
for va, sz, w, n in rows:
    mask = 0xffff if sz == 2 else 0xffffffff
    in_o = o is not None and word_at(o, va, sz) == (w & mask)
    if word_at(e, va - base, sz) == (w & mask):
        m += n; nm += 1
        if in_o: amb += n
    else:
        u += n; nu += 1
        if in_o: oo += n
line = f'IN {inn:,} base {base:#x} matched {m:,} ({nm} slots) unmatched {u:,} ({nu} slots) ambiguous {amb:,}'
if o is not None: line += f' other-only {oo:,} neither {u - oo:,}'
print(line)
if m == 0: sys.exit(1)
