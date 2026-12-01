#!/usr/bin/env python3
"""build-train.py OUT: Line B's SPEC train stages and overlays (runtime lane, 2026-12-01; the plan's phase 2 item 7).

Built and twin-checked now, booted only at the very end (phase 5). gcc train01 is its own kit (b5b2-gcctrain).

- The stages. Line B's test stages are P1's native test stages with only the image changed (their run.sh is
  byte-identical to perf/natstage/stages-frcdkmsa3/<bench>-native's, checked on mcf and imagick), so a Line B train
  stage is P1's native TRAIN stage (perf/natstage/stages-frcdkmsa3-train/<stage>) with only its one native image
  replaced: B5TL1's (the image of the campaign's test stage, c4/b5b2spec/board-stages/B5TL1) for CF and CS, the
  Plain-matched one (c4/plain/plain-stages/MANIFEST.json, sha256 checked) for PLM. plan.json's native.exes path is
  pointed at the new image. A full-tree compare asserts that nothing else differs.
- The overlays: the campaign's g1b overlay (SP-B5TL1-g1b/ovl; its init reads /stages.order and /stages.bound) with its
  stages replaced by ONE train stage, as b5b2-gcctrain. PLM's also takes the Plain campaign's one control change
  (smoke.dom -> plain-smoke). Every other file is asserted byte-identical to the campaign overlay.
- stage-root/{B5TL1,PLM}/<bench> for the graders (SPEC_STAGE_ROOT); xz's two commands are two stages, as P1's.
Refuses an existing OUT."""
import hashlib, json, os, shutil, subprocess, sys

H = os.environ['CAPSTONE_HDD']
P1 = f'{H}/perf/natstage/stages-frcdkmsa3-train'
B5 = f'{H}/c4/b5b2spec/board-stages/B5TL1'
MAN = f'{H}/c4/plain/plain-stages/MANIFEST.json'
OVL = f'{H}/trapk/fpga/spec/SP-B5TL1-g1b/ovl'
SMOKE, SMOKE_SHA = f'{H}/plaincamp/x/plain-smoke', '42e1f6d1b289fa93'
CONTROL_OLD = 'mkdir -p /tmp/run && cd /tmp/run && cp /smoke.dom . && ./smoke.dom; echo "TRAPTEST: control smoke.dom rc=$?"; cd /\n'
CONTROL_NEW = 'mkdir -p /tmp/run && cd /tmp/run && cp /plain-smoke . && ./plain-smoke; echo "TRAPTEST: control plain-smoke rc=$?"; cd /\n'
# stage (P1's directory name) -> (bench, per-stage bound in seconds: about 3x P1's Full train time on the board)
STAGES = {
    '500.perlbench_r-train-native': ('500.perlbench_r', 43200),
    '505.mcf_r-train-native': ('505.mcf_r', 21600),
    '519.lbm_r-train-native': ('519.lbm_r', 7200),
    '525.x264_r-train-native': ('525.x264_r', 108000),
    '538.imagick_r-train-native': ('538.imagick_r', 7200),
    '544.nab_r-train-native': ('544.nab_r', 7200),
    '557.xz_r-train-c0-native': ('557.xz_r', 21600),
    '557.xz_r-train-c1-native': ('557.xz_r', 21600),
}


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def tree(d):
    return {os.path.relpath(os.path.join(r, f), d): sha(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs}


def image(arm, bench):
    if arm == 'B5TL1':
        d = f'{B5}/{bench}/stage/bin/native'
        names = os.listdir(d)
        assert len(names) == 1, names
        return f'{d}/{names[0]}'
    ims = [s for s in json.load(open(MAN))['stages'] if s['arm'] == 'plain-matched' and s['bench'] == bench]
    assert len(ims) == 1 and len(ims[0]['images']) == 1, ims
    im = ims[0]['images'][0]
    src = im['source'].replace('<hdd>', H)
    if sha(src) != im['sha256']:
        sys.exit(f'{bench}: Plain native is not the MANIFEST image')
    return src


def stage(out, arm, name, bench):
    src, d = f'{P1}/{name}', f'{out}/stage/{arm}/{name}'
    shutil.copytree(src, d, symlinks=False)
    nd = f'{d}/stage/bin/native'
    names = os.listdir(nd)
    assert len(names) == 1, names
    new = image(arm, bench)
    os.remove(f'{nd}/{names[0]}'); shutil.copy2(new, f'{nd}/{names[0]}'); os.chmod(f'{nd}/{names[0]}', 0o755)
    pj = f'{d}/plan.json'
    p = json.load(open(pj))
    (k, _), = p['native']['exes'].items()
    p['native']['exes'][k] = new
    p['native']['line_b'] = f'{arm} image in place of P1 frcdkmsa3 (build-train.py); every other file is P1\'s'
    json.dump(p, open(pj, 'w'), indent=2)
    a, b = tree(src), tree(d)
    diff = sorted(x for x in set(a) | set(b) if a.get(x) != b.get(x))
    if diff != sorted([f'stage/bin/native/{names[0]}', 'plan.json']):
        sys.exit(f'{arm} {name}: unexpected differences {diff}')
    os.makedirs(f'{out}/stage-root/{arm}', exist_ok=True)
    os.symlink(d, f'{out}/stage-root/{arm}/{name}')
    return d, sha(new)


def overlay(out, arm, name, sd, bound):
    tag = 'CF' if arm == 'B5TL1' else 'PLM'
    dst = f'{out}/ovl/{tag}-{name}'
    shutil.copytree(OVL, dst, symlinks=True)
    shutil.rmtree(f'{dst}/stages'); os.makedirs(f'{dst}/stages')
    st = f'{arm}-{name}'
    shutil.copytree(f'{sd}/stage', f'{dst}/stages/{st}/stage')
    open(f'{dst}/stages.order', 'w').write(f'/stages/{st}\n')
    open(f'{dst}/stages.bound', 'w').write(f'{st} {bound}\n')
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
        sys.exit(f'{tag}-{name}: unexpected differences {diff}')
    if tree(f'{dst}/stages/{st}/stage') != tree(f'{sd}/stage'):
        sys.exit(f'{tag}-{name}: stage copy differs')
    with open(f'{dst}.manifest', 'w') as fo:
        for k, v in sorted(tree(dst).items()):
            fo.write(f'{v}  {k}\n')
    kb = int(subprocess.run(['du', '-sk', dst], capture_output=True, text=True).stdout.split()[0])
    return f'{tag}-{name}', kb


def main():
    out = sys.argv[1]
    if os.path.exists(out):
        sys.exit(f'{out} exists')
    os.makedirs(out)
    for name, (bench, bound) in STAGES.items():
        for arm in ('B5TL1', 'PLM'):
            sd, h = stage(out, arm, name, bench)
            o, kb = overlay(out, arm, name, sd, bound)
            print(f'{o:40} image {h[:16]}  overlay {kb} KB  bound {bound}')


main()
