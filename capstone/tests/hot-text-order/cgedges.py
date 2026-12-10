#!/usr/bin/env python3
"""cgedges.py PC_IN ELF OBJDUMP MATTR EDGES_OUT: hot-text-order rule (b)'s call graph, from an arm's own twin profile.
A call is a direct call that links ra: `jal <target>` (ra implied) or `jalr ra <target>` after its auipc, as objdump
resolves it to a symbol with no offset (`jalr ra`, `jalr N(ra)`; the first draft missed N(ra), 77.5 M executed calls on
Capstone). Its weight is the profile's execution count of that jal/jalr (mapped to ELF by
the one load offset that makes every executed word equal the ELF's). Edges (caller, callee) are summed; an edge with a
name the ELF defines more than once is left out and counted, as lld could not tell which one is meant. Indirect calls and
tail calls are not edges. Writes `caller callee weight` lines (lld --call-graph-ordering-file), weight > 0, heaviest
first. Exits 1 on no edges."""
import sys, re, subprocess, collections
from pcfunc_lib import load_pc, elf, word_at, find_base
pc, elfp, od, mattr, outp = sys.argv[1:]
rows, inn = load_pc(pc); e = elf(elfp); base = find_base(rows, e)
cnt = {}
for va, sz, w, n in rows:
    if word_at(e, va - base, sz) == (w & (0xffff if sz == 2 else 0xffffffff)): cnt[va - base] = n
defs = collections.Counter(n for _, n in e[2])
FUNC = re.compile(r'^[0-9a-f]+ <(.+)>:$')
INSN = re.compile(r'^\s*([0-9a-f]+):\s+(\S+)\s*(.*?)\s*<([^>+]+)>\s*$')
E = collections.Counter(); f = None; amb = ambw = calls = 0
args = [od, '-d', '--no-show-raw-insn'] + (['--mattr=' + mattr] if mattr != '-' else []) + [elfp]
for l in subprocess.run(args, capture_output=True, text=True).stdout.splitlines():
    m = FUNC.match(l)
    if m:
        if not m[1].startswith(('.L', '$')): f = m[1]
        continue
    m = INSN.match(l)
    if not m or not f: continue
    a, op, ops, tgt = int(m[1], 16), m[2], m[3].replace(' ', ''), m[4]
    if (op == 'jal' and ',' not in ops) or (op == 'jalr' and re.fullmatch(r'ra|-?(0x)?[0-9a-f]*\(ra\)', ops)):
        calls += 1; n = cnt.get(a, 0)
        if not n or tgt.startswith(('.L', '$')): continue
        if defs[f] != 1 or defs[tgt] != 1: amb += 1; ambw += n; continue
        E[(f, tgt)] += n
if not E: sys.exit('cgedges: no edges')
open(outp, 'w').write(''.join(f'{a} {b} {w}\n' for (a, b), w in sorted(E.items(), key=lambda x: (-x[1], x[0]))))
print(f'{pc}: static direct calls {calls:,}; edges {len(E):,}, weight {sum(E.values()):,}; '
      f'left out for a duplicated name {amb:,} sites, weight {ambw:,}')
