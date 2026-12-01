#!/usr/bin/env python3
"""splice-corpus.py SRC DST (nested lane, 2026-12-01): a board-like copy of a corpus twin capture for the reader's
negative controls. Into every line the reader matches (@@CASE-BEGIN/END, capstone-exec's domain fault line, VERDICT,
the drivers' ready/done marks, case=, CONTROL) it splices a kernel fragment or a ticker fragment at a random column,
seed 7, as the board console does. v2 adds part 2's markers (HIT below). Prints the number of spliced lines."""
import random, sys
src, dst = sys.argv[1], sys.argv[2]
random.seed(7)
HIT = ('@@CASE-BEGIN', '@@CASE-END', 'capstone-exec: domain fault', 'VERDICT', 'WM_DEFECT', 'PG_DEFECT', 'case=', 'CONTROL')
# v2 (2026-12-01, part 2): the markers the sqlite, pymalloc, abr, perl, mruby and juliet readers match as well
HIT += ('BEGIN', 'RETURNED', 'PYM ', 'ABR ', 'CPYTHON-OK', 'SMOKE_DONE', '[PASS]', '[FAIL]', 'SHIMOK', 'Calling ',
        'Finished ', 'OK-PROGRAM', 'RAND seed', '[runner]', '@@JBATCH', 'panic', 'Attempt to', '[CAPSTONE]')
out, n = [], 0
for ln in open(src, 'rb').read().decode(errors='replace').replace('\r', '').split('\n'):
    if len(ln) > 12 and any(h in ln for h in HIT):
        k = random.randrange(3, len(ln) - 2)
        frag = random.choice(['TRAPTEST: tick 5212.96\n', '[ 4321.123456] sublet: fault cause=7 pc=0x1234 address=0x0\n'])
        ln = ln[:k] + frag + ln[k:]; n += 1
    out.append(ln)
open(dst, 'w').write('\n'.join(out))
print('spliced', n, 'lines')
