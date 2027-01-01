#!/usr/bin/env python3
"""ucopy-read.py UART (runtime lane, 2027-01-02): the ucopy stage's verdict. PASS (exit 0) needs both runs ended rc 0, the three parts with their
full case counts (56320, 56320, 1760) and bad 0 in each run, and no UCOPY BAD line. Anything else is FAIL (exit 1); no part lines at all is NO DATA
(exit 2)."""
import re, sys
t = open(sys.argv[1], errors='replace').read()
parts = re.findall(r'UCOPY (out|in|clr) cases (\d+) bad (-?\d+)', t); bad = len(re.findall(r'UCOPY BAD', t))
if not parts: print('UCOPY NO DATA'); sys.exit(2)
want = [('out', '56320', '0'), ('in', '56320', '0'), ('clr', '1760', '0')] * 2
ok = parts == want and not bad and '@@UCOPY-DONE rc=0' in t and '@@UCOPY-REFUSALS rc=0' in t
print('UCOPY', 'PASS' if ok else 'FAIL', 'parts', parts, 'BAD lines', bad, 'refusals', len(re.findall(r'UCOPY (?:over|freed|prot)', t)))
sys.exit(0 if ok else 1)
