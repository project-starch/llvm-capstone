#!/usr/bin/env python3
"""mkinit.py SRC DST: the campaign /init plus HPM snapshots (b5b2-tagpath, runtime lane 2026-12-03): /hpmread at a 280 s
sleep (background), around every stage (rc preserved), and 'TRAPTEST: @@HPM hb-<uptime>' in the 120 s heartbeat."""
import sys
t = open(sys.argv[1]).read()
R = [('( while :; do sleep 120; echo "TRAPTEST: tick $(cut -d\' \' -f1 /proc/uptime)"; done ) &',
      '( while :; do sleep 120; echo "TRAPTEST: tick $(cut -d\' \' -f1 /proc/uptime)"; echo "TRAPTEST: $(/hpmread hb-$(cut -d\' \' -f1 /proc/uptime))"; done ) &'),
     ('mkdir -p /tmp/run && cd /tmp/run && cp /smoke.dom .',
      '/hpmread sleep0; sleep 280; /hpmread sleep1\nmkdir -p /tmp/run && cd /tmp/run && cp /smoke.dom .')]
for a, b in R:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
import re
m = re.search(r'\n(  bounded [^\n]*run\.sh\n)(  rc=\$\?\n)', t)
assert m and len(re.findall(r'\n  bounded [^\n]*run\.sh\n  rc=\$\?\n', t)) == 1
t = t[:m.start()] + '\n  /hpmread stage0-$n\n' + m.group(1) + m.group(2) + '  /hpmread stage1-$n\n' + t[m.end():]
open(sys.argv[2], 'w').write(t)
