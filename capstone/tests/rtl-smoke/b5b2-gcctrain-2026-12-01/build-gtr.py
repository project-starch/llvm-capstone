#!/usr/bin/env python3
"""build-gtr.py OUT: the gcc train01 kit's stages and overlays (runtime lane, 2026-12-01; PREREG.md).

The lead's rule: gcc is measured on train only. train01 is the paper's gcc footing (one of SPEC's three train inputs,
as P1 ran it). This script makes, under OUT (refuses an existing OUT):
- stage/B5TL1/502.gcc_r and stage/PLM/502.gcc_r: the campaign's Line B test stage (c4/b5b2spec/board-stages/B5TL1)
  with only the input changed to train: in/ holds SPEC's train control and train01.c (sha256 equal to the SPEC
  tree's data/train/input), run.sh has t1 -> train01 and "test" -> "train" in its two stage lines, plan.json is P1's
  train01 plan (size train, the same argv). PLM's native is the Plain-matched one from plain-stages/MANIFEST.json.
  Every other byte equals the test stage (checked: the run.sh diff is exactly those substitutions).
- ovl/CF (also CS's: one image, two seals) and ovl/PLM: the campaign's g1b overlay (SP-B5TL1-g1b/ovl; its init reads
  /stages.order and /stages.bound) with its stages replaced by the one gcc stage, bound 10,800 s. PLM's overlay also
  takes make-plain-overlays.py's one control change (smoke.dom -> plain-smoke). Every other file is asserted
  byte-identical to the campaign overlay.
- stage-root/{B5TL1,PLM}/502.gcc_r for the graders (SPEC_STAGE_ROOT)."""
import hashlib, json, os, re, shutil, sys

H = os.environ['CAPSTONE_HDD']
TEST = f'{H}/c4/b5b2spec/board-stages/B5TL1/502.gcc_r'
P1TRAIN = f'{H}/spec/stages-train-fair/502.gcc_r-train01-capstone-lifetimes-devmk-dcnofp'
SPECIN = f'{H}/spec/tree-board/SPEC17/benchspec/CPU/502.gcc_r/data/train/input'
MAN = f'{H}/c4/plain/plain-stages/MANIFEST.json'
OVL = f'{H}/trapk/fpga/spec/SP-B5TL1-g1b/ovl'
SMOKE, SMOKE_SHA = f'{H}/plaincamp/x/plain-smoke', '42e1f6d1b289fa93'
CONTROL_OLD = 'mkdir -p /tmp/run && cd /tmp/run && cp /smoke.dom . && ./smoke.dom; echo "TRAPTEST: control smoke.dom rc=$?"; cd /\n'
CONTROL_NEW = 'mkdir -p /tmp/run && cd /tmp/run && cp /plain-smoke . && ./plain-smoke; echo "TRAPTEST: control plain-smoke rc=$?"; cd /\n'
BOUND = 10800


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def tree(d):
    return {os.path.relpath(os.path.join(r, f), d): sha(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs}


def stage(out, arm):
    d = f'{out}/stage/{arm}/502.gcc_r'
    shutil.copytree(TEST, d)
    for f in ('control', 'train01.c'):
        if sha(f'{P1TRAIN}/stage/in/{f}') != sha(f'{SPECIN}/{f}'):
            sys.exit(f'{f}: P1 train input differs from the SPEC tree')
    os.remove(f'{d}/stage/in/t1.c')
    for f in ('control', 'train01.c'):
        shutil.copy2(f'{SPECIN}/{f}', f'{d}/stage/in/{f}')
    rs = open(f'{TEST}/stage/run.sh').read()
    new, n1 = re.subn(r'\bt1\.', 'train01.', rs)
    new, n2 = re.subn(r'502\.gcc_r test', '502.gcc_r train', new)
    if n1 < 5 or n2 != 3:  # the header comment, @@SPEC-STAGE and @@SPEC-DONE
        sys.exit(f'run.sh substitutions {n1} {n2}')
    # the diff must be exactly the substitutions
    back = new.replace('train01.', 't1.').replace('502.gcc_r train', '502.gcc_r test')
    if back != rs:
        sys.exit('run.sh: substitution not reversible')
    open(f'{d}/stage/run.sh', 'w').write(new)
    plan = json.load(open(f'{P1TRAIN}/plan.json'))
    if plan['size'] != 'train' or plan['commands'][0]['argv'][1:] != ['train01.c', '-O3', '-finline-limit=50000', '-o', 'train01.opts-O3_-finline-limit_50000.s']:
        sys.exit('P1 train plan is not train01')
    shutil.copy2(f'{P1TRAIN}/plan.json', f'{d}/plan.json')
    if arm == 'PLM':
        im = [s for s in json.load(open(MAN))['stages'] if s['arm'] == 'plain-matched' and s['bench'] == '502.gcc_r'][0]['images'][0]
        src = im['source'].replace('<hdd>', H)
        if sha(src) != im['sha256']:
            sys.exit('Plain gcc native is not the MANIFEST image')
        t = f'{d}/stage/bin/native/{im["name"]}'
        if not os.path.exists(t):
            sys.exit(f'no {im["name"]} in the stage')
        os.remove(t); shutil.copy2(src, t); os.chmod(t, 0o755)
    os.makedirs(f'{out}/stage-root/{arm}', exist_ok=True)
    os.symlink(d, f'{out}/stage-root/{arm}/502.gcc_r')
    return d


def overlay(out, name, arm, sd):
    dst = f'{out}/ovl/{name}'
    shutil.copytree(OVL, dst, symlinks=True)
    shutil.rmtree(f'{dst}/stages'); os.makedirs(f'{dst}/stages')
    st = f'{arm}-502.gcc_r'
    shutil.copytree(f'{sd}/stage', f'{dst}/stages/{st}/stage')
    open(f'{dst}/stages.order', 'w').write(f'/stages/{st}\n')
    open(f'{dst}/stages.bound', 'w').write(f'{st} {BOUND}\n')
    expect = {'stages.order', 'stages.bound'}
    if arm == 'PLM':
        if not sha(SMOKE).startswith(SMOKE_SHA):
            sys.exit('plain-smoke hash')
        os.remove(f'{dst}/smoke.dom'); shutil.copy2(SMOKE, f'{dst}/plain-smoke')
        t = open(f'{dst}/init').read()
        if t.count(CONTROL_OLD) != 1:
            sys.exit('control line not found once')
        open(f'{dst}/init', 'w').write(t.replace(CONTROL_OLD, CONTROL_NEW))
        expect |= {'init', 'smoke.dom', 'plain-smoke'}
    a = {k: v for k, v in tree(OVL).items() if not k.startswith('stages/')}
    b = {k: v for k, v in tree(dst).items() if not k.startswith('stages/')}
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k) and k not in expect)
    if diff:
        sys.exit(f'{name}: unexpected differences {diff}')
    if tree(f'{dst}/stages/{st}/stage') != tree(f'{sd}/stage'):
        sys.exit(f'{name}: stage copy differs')
    with open(f'{dst}.manifest', 'w') as fo:
        for k, v in sorted(tree(dst).items()):
            fo.write(f'{v}  {k}\n')
    print(f'{name}: {len(tree(dst))} files, stage {st}, bound {BOUND}')


def main():
    out = sys.argv[1]
    if os.path.exists(out):
        sys.exit(f'{out} exists')
    os.makedirs(out)
    cf = stage(out, 'B5TL1'); pl = stage(out, 'PLM')
    overlay(out, 'CF', 'B5TL1', cf)
    overlay(out, 'PLM', 'PLM', pl)
    for arm in ('B5TL1', 'PLM'):
        d = f'{out}/stage/{arm}/502.gcc_r/stage'
        print(arm, {k: v[:16] for k, v in tree(d).items() if not k.endswith('run.sh')}, 'run.sh', sha(f'{d}/run.sh')[:16])


main()
