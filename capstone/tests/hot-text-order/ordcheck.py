#!/usr/bin/env python3
"""ordcheck.py ELF ORDER [NM]: did the link apply ORDER? Reads ELF's function symbols (llvm-nm -n; t/T/w/W, no .L/$ labels).
For the names in ORDER that the ELF defines exactly once, their addresses must rise in ORDER's sequence; names defined
more than once (static duplicates) are counted and skipped. Prints how many were checked, how many are out of sequence,
and the span the first 90 % / all of ORDER's names now occupy. Exit 0 = applied, 1 = not applied, 2 = no data."""
import sys, subprocess, collections
elf, order = sys.argv[1:3]; nm = sys.argv[3] if len(sys.argv) > 3 else 'llvm-nm'
addr = collections.defaultdict(list); size = {}
for l in subprocess.run([nm, '-n', '-S', elf], capture_output=True, text=True).stdout.splitlines():
    w = l.split()
    if len(w) == 4 and w[2] in 'tTwW' and not w[3].startswith(('.L', '$')):
        addr[w[3]].append(int(w[0], 16)); size[w[3]] = int(w[1], 16)
names = [n.strip() for n in open(order) if n.strip()]
if not names or not addr: print('ordcheck: no data'); sys.exit(2)
seq = [(n, addr[n][0]) for n in names if len(addr.get(n, [])) == 1]
dup = sum(1 for n in names if len(addr.get(n, [])) > 1); missing = sum(1 for n in names if n not in addr)
bad = sum(1 for (a, x), (b, y) in zip(seq, seq[1:]) if y <= x)
def span(k):
    s = [addr[n][0] for n in names[:k] if n in addr]
    e = [addr[n][0] + size[n] for n in names[:k] if n in addr]
    return max(e) - min(s) if s else 0
print(f'{elf}: order {len(names)} names; checked {len(seq)}, out of sequence {bad}; duplicates {dup}; absent {missing}; '
      f'span of the first 546 {span(546):,} B, of all {span(len(names)):,} B')
sys.exit(0 if seq and bad == 0 else 1)
