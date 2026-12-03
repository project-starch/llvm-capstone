#!/usr/bin/env python3
"""make-renew2.py (nested lane, 2026-12-03): the stages and overlays for perl-fullren against perl-full on suns.pl and
test.pl on the trap-route twin (runtime's request after the makerand reading, renew/twin-*).

Images (ports/exes, stripped): stock = perl-stock f3c8c80d (B5TL1's own), full = perl-full b4eb3e6f, fullren =
perl-fullren d5cb32d6.

suns.pl: stages-suns/<img>/B5TL1T-500.perlbench_r is the port's makerand stage (ports/stages/500.perlbench_r) with
  - its one command replaced by SPEC's train suns.pl command (`-I. -I./lib suns.pl > suns.out`), as the FRCDKMSa3 train
    stage runs it, and its in/ replaced by that stage's suns.pl, WORDS and lib/;
  - plan.json cut to that command and its specdiff against data/train/output/suns.out;
  - the image replaced.
  root-suns-<img>/B5TL1T/500.perlbench_r/plan.json is the grader's copy.
test.pl: ovl-test/<img>/ is the perl full test's CF overlay (fulltest/ovl1/cf: init, psel, smoke.dom, probes.list) with
  its stage renamed B5TL1Q-500.perlbench_r, /stages.order and /stages.bound naming that stage only (21,600 s), and the
  image replaced. root-test-<img>/B5TL1Q/500.perlbench_r/plan.json is the grader's copy.
Refuses to overwrite. Prints every output's sha256 manifest."""
import hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path

B = Path('<hdd>/nested/b5b2')
X = B / 'ports'
O = X / 'renew2'
TRAIN = Path('<hdd>/perf/natstage/stages-frcdkmsa3-train/500.perlbench_r-train-native')
PORT = X / 'stages/500.perlbench_r'
FT = B / 'fulltest/ovl1/cf'
IMG = {'stock': ('perl-stock', 'f3c8c80d71844564'), 'full': ('perl-full', 'b4eb3e6f267f5f34'),
       'fullren': ('perl-fullren', 'd5cb32d6f0bd75b0')}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sub1(t, old, new, n=1):
    t2, k = re.subn(re.escape(old), new.replace('\\', '\\\\'), t)
    assert k == n, f'{old!r}: {k} matches, expected {n}'
    return t2


def image(name):
    src, want = IMG[name]
    p = X / 'exes' / f'{src}.strip.dom'
    h = sha(p)
    assert h.startswith(want), f'{p}: {h[:16]} != {want}'
    return p, h


def put_image(stage_dir, name):
    p, h = image(name)
    d = stage_dir / 'stage/bin/native'
    ex = list(d.iterdir())
    assert [e.name for e in ex] == ['perlbench_r_base.native'], ex
    (d / 'perlbench_r_base.native').unlink()
    shutil.copy2(p, d / 'perlbench_r_base.native')
    os.chmod(d / 'perlbench_r_base.native', 0o755)
    return p, h


def suns(name):
    sd = O / 'stages-suns' / name / 'B5TL1T-500.perlbench_r'
    shutil.copytree(PORT, sd, symlinks=True)
    # inputs: suns.pl, WORDS and lib/ from the train stage
    shutil.rmtree(sd / 'stage/in')
    (sd / 'stage/in').mkdir()
    for f in ('suns.pl', 'WORDS'):
        shutil.copy2(TRAIN / 'stage/in' / f, sd / 'stage/in' / f)
    shutil.copytree(TRAIN / 'stage/in/lib', sd / 'stage/in/lib', symlinks=True)
    r = (sd / 'stage/run.sh').read_text()
    r = sub1(r, '# SPEC 500.perlbench_r test:', '# renew2 (nested lane, 2026-12-03): the port stage with SPEC\'s train suns.pl '
             'command in place of the port stage\'s own, as the FRCDKMSa3 train stage runs it.\n# SPEC 500.perlbench_r test:')
    r = sub1(r, '@@SPEC-STAGE 500.perlbench_r test arms=capstone-lifetimes commands=1',
             '@@SPEC-STAGE 500.perlbench_r train arms=capstone-lifetimes commands=1')
    r = sub1(r, '"/tmp/nt/b/perlbench_r_base.native" -I. -I./lib makerand.pl > makerand.out 2>> makerand.err',
             '"/tmp/nt/b/perlbench_r_base.native" -I. -I./lib suns.pl > suns.out 2>> suns.err')
    r = sub1(r, 'grep -a CAPSTONE_VM_STATS makerand.err', 'grep -a CAPSTONE_VM_STATS suns.err')
    r = sub1(r, 'if [ -f makerand.err ] && [ $(wc -c < makerand.err) -le ${SPEC_INBAND_MAX:-65536} ]; then echo "@@SPEC-FILE capstone-lifetimes makerand.err"; gzip -9c makerand.err',
             'if [ -f suns.err ] && [ $(wc -c < suns.err) -le ${SPEC_INBAND_MAX:-65536} ]; then echo "@@SPEC-FILE capstone-lifetimes suns.err"; gzip -9c suns.err')
    r = sub1(r, 'if [ -f makerand.out ] && [ $(wc -c < makerand.out) -le ${SPEC_INBAND_MAX:-65536} ]; then echo "@@SPEC-FILE capstone-lifetimes makerand.out"; gzip -9c makerand.out',
             'if [ -f suns.out ] && [ $(wc -c < suns.out) -le ${SPEC_INBAND_MAX:-65536} ]; then echo "@@SPEC-FILE capstone-lifetimes suns.out"; gzip -9c suns.out')
    r = sub1(r, '@@SPEC-DONE 500.perlbench_r test', '@@SPEC-DONE 500.perlbench_r train')
    assert 'makerand' not in r, 'makerand left in run.sh'
    (sd / 'stage/run.sh').write_text(r)
    tp = json.loads((TRAIN / 'plan.json').read_text())
    p = json.loads((sd / 'plan.json').read_text())
    ci = [i for i, c in enumerate(tp['commands']) if c['output'] == 'suns.out']
    vi = [i for i, c in enumerate(tp['host_validation']) if c['argv'][-1] == 'suns.out']
    assert len(ci) == 1 and len(vi) == 1
    p['size'] = 'train'
    p['commands'] = [tp['commands'][ci[0]]]
    p['host_validation'] = [tp['host_validation'][vi[0]]]
    p['outputs'] = ['suns.err', 'suns.out']
    p['inputs'] = {k: v for k, v in tp['inputs'].items() if k in ('suns.pl', 'WORDS') or k.startswith('lib/')}
    for k, v in p['inputs'].items():
        assert sha(sd / 'stage/in' / k) == v, k
    staged = sorted(str(q.relative_to(sd / 'stage/in')) for q in (sd / 'stage/in').rglob('*') if q.is_file())
    assert staged == sorted(p['inputs']), 'staged inputs != plan inputs'
    p.pop('perl_pack_stub', None); p.pop('selection', None)
    ip, ih = put_image(sd, name)
    p['renew2'] = dict(workload='suns.pl (train)', arm=IMG[name][0], image=str(ip), image_sha256=ih,
                       from_stage=str(PORT), inputs_from=str(TRAIN), built_by=str(O / 'make-renew2.py'))
    (sd / 'plan.json').write_text(json.dumps(p, indent=1) + '\n')
    rt = O / f'root-suns-{name}/B5TL1T/500.perlbench_r'
    rt.mkdir(parents=True)
    shutil.copy2(sd / 'plan.json', rt / 'plan.json')
    return sd


def test(name):
    od = O / 'ovl-test' / name
    shutil.copytree(FT, od, symlinks=True)
    old = od / 'stages/B5TL1-500.perlbench_r'
    sd = od / 'stages/B5TL1Q-500.perlbench_r'
    old.rename(sd)
    assert (od / 'stages.order').read_text() == '/stages/B5TL1-500.perlbench_r\n'
    assert (od / 'stages.bound').read_text() == 'B5TL1-500.perlbench_r 21600\n'
    (od / 'stages.order').write_text('/stages/B5TL1Q-500.perlbench_r\n')
    (od / 'stages.bound').write_text('B5TL1Q-500.perlbench_r 21600\n')
    p = json.loads((sd / 'plan.json').read_text())
    ip, ih = put_image(sd, name)
    p['renew2'] = dict(workload='makerand.pl + test.pl (test)', arm=IMG[name][0], image=str(ip), image_sha256=ih,
                       from_overlay=str(FT), built_by=str(O / 'make-renew2.py'))
    (sd / 'plan.json').write_text(json.dumps(p, indent=1) + '\n')
    rt = O / f'root-test-{name}/B5TL1Q/500.perlbench_r'
    rt.mkdir(parents=True)
    shutil.copy2(sd / 'plan.json', rt / 'plan.json')
    return od


def main():
    for d in ('stages-suns', 'ovl-test'):
        if (O / d).exists():
            sys.exit(f'STOP {O / d} exists')
    out = []
    for n in IMG:
        out.append(suns(n))
        out.append(test(n))
    for d in out:
        links = [str(q) for q in d.rglob('*') if q.is_symlink()]
        assert not links, links
        fs = sorted(q for q in d.rglob('*') if q.is_file())
        man = ''.join(f'{sha(q)}  {q.relative_to(d)}\n' for q in fs)
        (d.parent / f'{d.name}.sha256').write_text(man)
    print('\n'.join(f'{sha(q)[:16]}  {q.relative_to(O)}' for q in sorted(O.rglob('perlbench_r_base.native'))))
    print('\n'.join(f'{sha(q)[:16]}  {q.relative_to(O)}' for q in sorted(O.rglob('run.sh'))))


main()
