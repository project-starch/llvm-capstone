#!/usr/bin/env python3
"""make-board-kit.py SRC DST SPEC (nested lane, 2026-11-26): a B5b-2 board overlay from a twin-qualified one, changed
only in time limits and time stamps, so that a slower board cannot cut a reading:
  - /init becomes trapk/fpga/init-ordered-bound (runtime's: the same /init plus a per-stage bound read from
    /stages.bound, "<stage dir> <seconds>", default 3600, and an optional /stages.order). The script checks that the
    two files differ only there, against SRC's /init.
  - /stages.bound is written from SPEC: one "<stage> <seconds>" line per stage in SRC, and every stage must be named.
  - Inside each stage's run.sh, the per-run watchdog sleeps named in SPEC ("timeout <old> <new>") are replaced. So is
    the matching header field (`per=<old>` for SQLite, `run_timeout=<old>` for PHP). Every replacement is counted
    against the number of runs the stage declares.
  - After each run's end line (`@@CASE-END`, `@@CPY-END`, `VM_EXIT:<name>:<rc>`, `RG_END:`), the script adds
    `echo "@@UP <uptime>"`. That line falls outside every reader's run text: the readers take BEGIN..END. With it the
    capture times each run, on the board as on the twin.
Refuses an existing DST. Prints a manifest of every file that changed."""
import re, shutil, subprocess, sys
from pathlib import Path
src, dst, spec = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
INIT = Path('<hdd>/capstone/trapk/fpga/init-ordered-bound')
assert not dst.exists(), dst
bounds, timeouts = {}, {}
for line in spec.read_text().splitlines():
    f = line.split()
    if not f or f[0].startswith('#'):
        continue
    if f[0] == 'timeout':
        timeouts[int(f[1])] = int(f[2])
    else:
        bounds[f[0]] = int(f[1])
stages = sorted(p.name for p in (src / 'stages').iterdir())
assert set(stages) == set(bounds), (stages, sorted(bounds))
# the init swap: SRC's /init must be the compiler's, differing from init-ordered-bound only in the stage loop
d = subprocess.run(['diff', str(src / 'init'), str(INIT)], capture_output=True, text=True).stdout
changed = [l for l in d.splitlines() if l[:1] in '<>']
assert all(re.search(r'stages|bounded|stage \$n bound|^> +#', l) for l in changed), changed
shutil.copytree(src, dst, symlinks=True)
shutil.copy2(INIT, dst / 'init')
(dst / 'stages.bound').write_text(''.join(f'{s} {bounds[s]}\n' for s in stages))
STAMP = 'echo "@@UP $(cut -d\' \' -f1 /proc/uptime)"'
END = re.compile(r'^echo (?:"@@CASE-END |"@@CPY-END |VM_EXIT:\S+:\$__rc$|RG_END:)')
for s in stages:
    p = dst / 'stages' / s / 'stage/run.sh'
    t = p.read_text()
    lines = t.split('\n')
    runs = sum(1 for l in lines if END.match(l))
    for old, new in timeouts.items():
        n = len(re.findall(rf'\( sleep {old}; kill -9 ', t))
        if n:
            assert n == runs, (s, old, n, runs)
            t = t.replace(f'( sleep {old}; kill -9 ', f'( sleep {new}; kill -9 ')
            for fld in ('per', 'run_timeout'):
                t, k = re.subn(rf'\b{fld}={old}\b', f'{fld}={new}', t)
                assert k <= 1, (s, fld, k)
    out = []
    for l in t.split('\n'):
        out.append(l)
        if END.match(l):
            out.append(STAMP)
    t = '\n'.join(out)
    assert t.count(STAMP) == runs, (s, runs)
    p.write_text(t)
    print(f'{s}: bound {bounds[s]} s; {runs} runs stamped; watchdogs now '
          f'{sorted(set(re.findall(r"[(] sleep (\d+); kill -9 ", t)))}')
print('changed: /init, /stages.bound, ' + ', '.join(f'stages/{s}/stage/run.sh' for s in stages))
