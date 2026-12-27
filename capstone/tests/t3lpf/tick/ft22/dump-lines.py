#!/usr/bin/env python3
"""Line-length check of a tick-log dump on a board console (PREREG-board-pl.md Amendment 6c).
Usage: dump-lines.py <uart.txt>
Between @@TICKLOG-BEGIN and @@TICKLOG-END, every line is a 76-character base64 line, a shorter last base64 line, or a
'TRAPTEST: tick' line from /init (the reader strips those). Anything else is a damaged line.
Exit 0: no damaged line. Exit 1: damaged lines, listed. Exit 2: no complete dump block in the file."""
import sys, re, collections
B64 = re.compile(rb'^[A-Za-z0-9+/=]+$')
TICK = re.compile(rb'^TRAPTEST: tick')
def main():
    if len(sys.argv) != 2:
        print(__doc__); return 2
    L = open(sys.argv[1], 'rb').read().split(b'\n')
    marks = lambda m: [i for i, x in enumerate(L) if x.rstrip(b'\r') == m]
    bs, es = marks(b'@@TICKLOG-BEGIN'), marks(b'@@TICKLOG-END')
    if len(bs) != 1 or len(es) != 1 or es[0] <= bs[0]:
        print('NO BLOCK: BEGIN lines %d, END lines %d' % (len(bs), len(es))); return 2
    b, e = bs[0], es[0]
    blk = [(i + 1, L[i].rstrip(b'\r')) for i in range(b + 1, e)]
    ticks = [n for n, x in blk if TICK.match(x)]
    data = [(n, x) for n, x in blk if B64.match(x)]
    foreign = [(n, x[:40]) for n, x in blk if not B64.match(x) and not TICK.match(x)]
    if not data:
        print('NO BLOCK: no base64 line between the markers'); return 2
    short = [(n, len(x)) for n, x in data[:-1] if len(x) != 76]
    tail = len(data[-1][1])
    chars = sum(len(x) for _, x in data)
    print('block: file lines %d-%d, %d lines: %d base64, %d tick, %d foreign; base64 chars %d; last line %d chars'
          % (b + 2, e, len(blk), len(data), len(ticks), len(foreign), chars, tail))
    print('lengths:', dict(sorted(collections.Counter(len(x) for _, x in data).items())))
    bad = False
    if tail > 76:
        print('DAMAGED: last base64 line is %d chars' % tail); bad = True
    for n, l in short:
        print('DAMAGED: file line %d, %d chars, at %.1f %% of the block' % (n, l, 100.0 * (n - b) / (e - b))); bad = True
    for n, x in foreign:
        print('DAMAGED: file line %d, foreign line %r' % (n, x)); bad = True
    if bad:
        return 1
    print('CLEAN: no damaged line')
    return 0
sys.exit(main())
