"""mk-roj.py OUTDIR: run-one-j.sh = run-one-i.sh (0f661b500f7abbbd) and run-one-j-rt.sh = run-one-i-rt.sh (e340181839f51cbb)
for the external initrd and train-length rows. Every substitution asserted."""
import hashlib, sys
X = '<HDD>/capstone/b5b2linux'; O = sys.argv[1]
def h16(s): return hashlib.sha256(s.encode()).hexdigest()[:16]
def sub(old, new, s):
    n = s.count(old); assert n == 1, (n, old[:80]); return s.replace(old, new)
s = open(f'{X}/run-one-i.sh').read(); assert h16(s) == '0f661b500f7abbbd'
s = sub('#!/bin/bash\n# run-one-i.sh: ',
        '#!/bin/bash\n# run-one-j.sh (board lane, 2026-12-15, for SPEC train on Optimized): run-one-i.sh with three changes. (1) The runner is\n'
        '# run_sup_bare-linux6.py: linux5 plus an optional EXTERNAL INITRD, LX_INITRD=<path>:<sha256>:<addr> (P1 Addenda 229/231).\n'
        '# (2) Before the busy check, ir-gate.py: the initrd\'s sha256, and the firmware\'s single DTB naming exactly initrdmem=<addr>,<size>\n'
        '# for it; without LX_INITRD the DTB must name none. A refusal is a STOP before any board use. (3) The busy holder lives\n'
        '# BND + 1800 s (the runner\'s own timeout BND + 900, plus the readbacks and upload around it), not 7200 s, so a 15-40 h row\n'
        '# never reads free while it runs (runtime\'s request, 2026-12-15). Otherwise run-one-i.sh, whose header follows.\n'
        '# run-one-i.sh: ', s)
s = sub('''  [ -s $UF ] || { log "STOP: no url file"; exit 2; }
''', '''  [ -s $UF ] || { log "STOP: no url file"; exit 2; }
  G=$(python3 -I $X/ir-gate.py $IMG "${LX_INITRD:-}" 2>&1); [ $? = 0 ] || { log "STOP: $G; no booking, no load"; exit 2; }; log "$G"
''', s)
s = sub('run_sup_bare-hold.py $HSTOP 7200 <', 'run_sup_bare-hold.py $HSTOP $((BND + 1800)) <', s)
s = sub('LX_SILENCE_S=${LX_SILENCE_S:-1200}\n', 'LX_SILENCE_S=${LX_SILENCE_S:-1200} LX_INITRD=${LX_INITRD:-}\n', s)
s = sub('python3 $X/run_sup_bare-linux5.py >', 'python3 $X/run_sup_bare-linux6.py >', s)
open(f'{O}/run-one-j.sh', 'w').write(s); print('run-one-j.sh', h16(s))
r = open(f'{X}/run-one-i-rt.sh').read(); assert h16(r) == 'e340181839f51cbb'
r = sub('#!/bin/bash\n# run-one-i-rt.sh: run-one-h-rt.sh around run-one-i.sh.',
        '#!/bin/bash\n# run-one-j-rt.sh: run-one-i-rt.sh around run-one-j.sh (the external initrd, the long holder). Its header follows.\n'
        '# run-one-i-rt.sh: run-one-h-rt.sh around run-one-i.sh.', r)
r = sub('RUN=${RT_TEST_RUN:-$X/run-one-i.sh}', 'RUN=${RT_TEST_RUN:-$X/run-one-j.sh}', r)
open(f'{O}/run-one-j-rt.sh', 'w').write(r); print('run-one-j-rt.sh', h16(r))
