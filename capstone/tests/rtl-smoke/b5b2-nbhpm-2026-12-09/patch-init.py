#!/usr/bin/env python3
"""patch-init.py INIT: bracket every stage's run.sh with /hpmread stage0-$n / stage1-$n (rc kept), and add one idle
pair (/hpmread idle0; sleep 30; /hpmread idle1) before the control. Asserts each anchor matches exactly once."""
import re, sys
p = sys.argv[1]; t = open(p).read()
t, n = re.subn(r'^(\s*)(bounded \S+ sh \$s/stage/run\.sh)\n\1rc=\$\?\n',
               lambda m: f'{m[1]}/hpmread stage0-$n\n{m[1]}{m[2]}\n{m[1]}rc=$?\n{m[1]}/hpmread stage1-$n\n', t, flags=re.M)
assert n == 1, ('stage anchor', n)
t, n = re.subn(r'^(mkdir -p /tmp/run && cd /tmp/run && cp /(?:smoke\.dom|plain-smoke) )', r'/hpmread idle0; sleep 30; /hpmread idle1\n\1', t, flags=re.M)
assert n == 1, ('control anchor', n)
open(p, 'w').write(t)
print('patched', p)
