#!/usr/bin/env python3
"""Amendment 6: remove exactly the kernel's one-per-boot `[<uptime>] random: crng init done` printk from a board
capture, byte-exact, and nothing else. Usage: strip-crng.py <in uart.txt> <out uart.txt>.
Prints `removed=<n> bytes=<b>`; exits 1 if the output is not the input minus exactly the matched bytes, or if more
than one match is found (the printk is once per boot, so two matches mean the pattern is wrong for this capture)."""
import re, sys
PAT = re.compile(rb'\[\s*\d+\.\d+\] random: crng init done\r?\n?')
src = open(sys.argv[1], 'rb').read()
hits = PAT.findall(src)
out = PAT.sub(b'', src)
if len(hits) > 1:
    sys.exit(f'more than one crng line ({len(hits)}): not this rule\'s case')
if len(src) - len(out) != sum(map(len, hits)):
    sys.exit('length check failed')
if not hits and out != src:
    sys.exit('no match but output differs')
open(sys.argv[2], 'wb').write(out)
print(f'removed={len(hits)} bytes={sum(map(len, hits))}')
