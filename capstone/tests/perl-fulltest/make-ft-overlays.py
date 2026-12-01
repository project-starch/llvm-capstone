#!/usr/bin/env python3
"""make-ft-overlays.py OUT (nested lane, 2026-12-01): the perl full-test overlays, one for CF and CS (the same files;
the kernel differs) and one for Plain-matched (PLM). Each is the campaign's x264b overlay shape
($H/trapk/fpga/spec/SP-B5TL1-x264b/ovl: its /init, which reads /stages.bound, and its smoke.dom) with:
- one stage, the campaign's perlbench full-test stage ($H/c4/b5b2spec/board-stages/B5TL1/500.perlbench_r: makerand.pl
  then test.pl under the native harness natperl, each script a domain leaf), unedited apart from ONE added line after
  `export CAPSTONE_VM_STATS=1`: `export PATH=/sbin:/usr/sbin:/bin:/usr/bin` (busybox init's default; the same line on
  every arm; env1's);
- /stages.bound `<stage> 21600` (the plan's bound of about 20,000 s; P1 Full ran the full test in 13,075 s);
- CF/CS only: the runtime lane's loader check, /psel/psel.native and /psel/psel.dom (eec377a9943a6e3f), run by /init
  after the control and before the stage, each line prefixed `@@PSEL native ` / `@@PSEL protected `, with its rc;
- PLM: as make-plain-overlays.py (runtime lane) makes a Plain overlay: the stage renamed PLM-500.perlbench_r, its
  image replaced by the MANIFEST's plain-matched perlbench (checked by full sha256), smoke.dom replaced by plain-smoke
  (42e1f6d1) and /init's control line by the plain-smoke line; no /psel.
Writes OUT/cf, OUT/plm and OUT/stage-root/{B5TL1,PLM}/500.perlbench_r (the grader's references: the stage as built).
Every file not named above is asserted byte-identical to its source. Refuses an existing OUT."""
import hashlib, json, os, shutil, sys
H = '<hdd>/capstone'
OVL = f'{H}/trapk/fpga/spec/SP-B5TL1-x264b/ovl'
STG = f'{H}/c4/b5b2spec/board-stages/B5TL1/500.perlbench_r'
PSEL = f'{H}/trapk/fpga-psel/test'
MAN = f'{H}/c4/plain/plain-stages/MANIFEST.json'
SMOKE = f'{H}/plaincamp/x/plain-smoke'
PATHLINE = 'export PATH=/sbin:/usr/sbin:/bin:/usr/bin   # perl full test (nested lane, 2026-12-01): busybox init\'s default, the same on every arm\n'
CONTROL_OLD = 'mkdir -p /tmp/run && cd /tmp/run && cp /smoke.dom . && ./smoke.dom; echo "TRAPTEST: control smoke.dom rc=$?"; cd /\n'
CONTROL_NEW = 'mkdir -p /tmp/run && cd /tmp/run && cp /plain-smoke . && ./plain-smoke; echo "TRAPTEST: control plain-smoke rc=$?"; cd /\n'
PSELBLOCK = '''# perl full test (nested lane): the pselect6 loader's directed check (runtime's psel.c), native then protected
if [ -d /psel ]; then
  /psel/psel.native > /tmp/psn.out 2>&1; r=$?; sed 's/^/@@PSEL native /' /tmp/psn.out; echo "@@PSEL native rc=$r"
  mkdir -p /tmp/run && cd /tmp/run && cp /psel/psel.dom . && ./psel.dom > /tmp/psp.out 2>&1; r=$?; cd /
  sed 's/^/@@PSEL protected /' /tmp/psp.out; echo "@@PSEL protected rc=$r"
  busybox dmesg | grep -E "sublet: (fault|call)" | sed 's/^/@@PSEL dmesg /'
fi
'''
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
tree = lambda d: {os.path.relpath(os.path.join(r, f), d): sha(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs}
out = sys.argv[1]
assert not os.path.exists(out), out
assert sha(f'{PSEL}/psel.dom').startswith('eec377a9943a6e3f')
assert sha(SMOKE).startswith('42e1f6d1b289fa93')
nat = [s for s in json.load(open(MAN))['stages'] if s['arm'] == 'plain-matched' and s['bench'] == '500.perlbench_r']
assert len(nat) == 1
im = nat[0]['images'][0]; plm_src = im['source'].replace('<hdd>', H)
assert sha(plm_src) == im['sha256'] and im['sha256'].startswith('b91c1c2fbfe816b1'), plm_src
init0 = open(f'{OVL}/init').read()
assert init0.count(CONTROL_OLD) == 1
for arm in ('cf', 'plm'):
    d = f'{out}/{arm}'
    os.makedirs(f'{d}/stages')
    sname = 'B5TL1-500.perlbench_r' if arm == 'cf' else 'PLM-500.perlbench_r'
    shutil.copytree(STG, f'{d}/stages/{sname}', symlinks=True)
    rs = f'{d}/stages/{sname}/stage/run.sh'
    t = open(rs).read(); anchor = 'export CAPSTONE_VM_STATS=1\n'
    assert t.count(anchor) == 1 and 'export PATH=' not in t
    open(rs, 'w').write(t.replace(anchor, anchor + PATHLINE))
    init = init0.replace(CONTROL_OLD, (CONTROL_OLD if arm == 'cf' else CONTROL_NEW) + PSELBLOCK)
    open(f'{d}/init', 'w').write(init); os.chmod(f'{d}/init', 0o755)
    shutil.copy2(f'{OVL}/probes.list', f'{d}/probes.list')
    open(f'{d}/stages.bound', 'w').write(f'{sname} 21600\n')
    open(f'{d}/stages.order', 'w').write(f'/stages/{sname}\n')
    if arm == 'cf':
        shutil.copy2(f'{OVL}/smoke.dom', f'{d}/smoke.dom')
        os.makedirs(f'{d}/psel'); shutil.copy2(f'{PSEL}/psel.native', f'{d}/psel/'); shutil.copy2(f'{PSEL}/psel.dom', f'{d}/psel/')
    else:
        shutil.copy2(SMOKE, f'{d}/plain-smoke')
        tgt = f'{d}/stages/{sname}/stage/bin/native/perlbench_r_base.native'
        assert os.path.isfile(tgt)
        os.remove(tgt); shutil.copy2(plm_src, tgt); os.chmod(tgt, 0o755)
    # every stage file but run.sh (and PLM's image) equals the campaign stage's
    a, b = tree(STG), tree(f'{d}/stages/{sname}')
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    want = ['stage/run.sh'] + (['stage/bin/native/perlbench_r_base.native'] if arm == 'plm' else [])
    assert diff == sorted(want), (arm, diff)
    root = f'{out}/stage-root/{"B5TL1" if arm == "cf" else "PLM"}'
    os.makedirs(root); shutil.copytree(f'{d}/stages/{sname}', f'{root}/500.perlbench_r', symlinks=True)
    assert not any(os.path.islink(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)
    print(f'== {arm}')
    for k, v in sorted(tree(d).items()):
        if '/in/' not in k:
            print(v[:16], k)
    print(f'   (+ {sum(1 for k in tree(d) if "/in/" in k)} input files, equal to the campaign stage\'s)')
