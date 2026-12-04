#!/usr/bin/env python3
"""make-stack-ovl.py VARIANT (nested lane, 2026-12-04): the perl full-test overlay with the stacked stock image.
Copies fulltest/ovl1/cf (CF and CS use the same files) to stack/ovl-<v>, replaces stage/bin/native/perlbench_r_base.native
by stack/exes/perl-<v>.strip.dom, records the image in plan.json (executables + 'stack'), and writes the grader's root
stack/stage-root-<v>/B5TL1/500.perlbench_r (fulltest/ovl1/stage-root's, with that plan.json). Every other file is
asserted byte-identical to its source. Refuses an existing output."""
import hashlib, json, os, shutil, sys
from pathlib import Path
F = Path('<hdd>/nested/b5b2/fulltest/ovl1'); S = Path('<hdd>/nested/b5b2/stack')
v = sys.argv[1]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
tree = lambda d: {str(p.relative_to(d)): sha(p) for p in sorted(Path(d).rglob('*')) if p.is_file()}
img = S / f'exes/perl-{v}.strip.dom'; ih = sha(img)
od, rd = S / f'ovl-{v}', S / f'stage-root-{v}'
assert not od.exists() and not rd.exists()
shutil.copytree(F / 'cf', od, symlinks=True); shutil.copytree(F / 'stage-root', rd, symlinks=True)
shutil.rmtree(rd / 'PLM')
sd = od / 'stages/B5TL1-500.perlbench_r'
nd = sd / 'stage/bin/native'
assert sorted(e.name for e in nd.iterdir()) == ['perlbench_r_base.native']
old = sha(nd / 'perlbench_r_base.native'); assert old.startswith('f3c8c80d71844564'), old
(nd / 'perlbench_r_base.native').unlink(); shutil.copy2(img, nd / 'perlbench_r_base.native'); os.chmod(nd / 'perlbench_r_base.native', 0o755)
p = json.loads((sd / 'plan.json').read_text())
assert p['executables'] == {'trap-route': {'perlbench_r_base.native': old}}
p['executables'] = {'trap-route': {'perlbench_r_base.native': ih}}
p['stack'] = dict(image=str(img), image_sha256=ih, replaced=old, from_overlay=str(F / 'cf'), built_by=str(S / 'make-stack-ovl.py'),
                  sdk=str(S / f'sdk-arm-{v}'), note='stock B5TL1 perlbench, B5TL1 flags, dev a638d7956e6b SDK' + (', libc -capstone-direct-calls -fjump-tables' if v == 'dcj' else ''))
(sd / 'plan.json').write_text(json.dumps(p, indent=1) + '\n')
shutil.copy2(sd / 'plan.json', rd / 'B5TL1/500.perlbench_r/plan.json')
a, b = tree(F / 'cf'), tree(od)
assert set(a) == set(b), set(a) ^ set(b)
diff = sorted(k for k in a if a[k] != b[k])
assert diff == ['stages/B5TL1-500.perlbench_r/plan.json', 'stages/B5TL1-500.perlbench_r/stage/bin/native/perlbench_r_base.native'], diff
ra, rb = tree(F / 'stage-root/B5TL1'), tree(rd / 'B5TL1')
assert set(ra) == set(rb) and sorted(k for k in ra if ra[k] != rb[k]) == ['500.perlbench_r/plan.json']
assert os.access(od / 'init', os.X_OK)
print(f'ovl-{v}: image {ih[:16]} (was {old[:16]}); files {len(b)}, differing from ovl1/cf: {diff}; stage-root-{v} ok')
