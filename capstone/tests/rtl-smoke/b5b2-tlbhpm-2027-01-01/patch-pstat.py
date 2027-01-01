#!/usr/bin/env python3
"""patch-pstat.py INIT: after patch-init.py, put '/pstat stage0-$n' before and '/pstat stage1-$n' after each /hpmread pair, outside
the counter window. Asserts one match each."""
import re, sys
p = sys.argv[1]; t = open(p).read()
t, a = re.subn(r'^(\s*)/hpmread stage0-\$n$', r'\1/pstat stage0-$n\n\1/hpmread stage0-$n', t, flags=re.M)
t, b = re.subn(r'^(\s*)/hpmread stage1-\$n$', r'\1/hpmread stage1-$n\n\1/pstat stage1-$n', t, flags=re.M)
assert (a, b) == (1, 1), (a, b)
open(p, 'w').write(t); print('pstat patched', p)
