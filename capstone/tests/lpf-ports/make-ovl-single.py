#!/usr/bin/env python3
"""make-ovl-single.py (nested lane, 2026-12-11): single-stage gcc port overlays, made as lpfkit-sc's CF-SC-LFC-gtr was:
lpfkit-sc/ovl-gtr copied whole with only stages/B5TL1-502.gcc_r/stage/bin/native/cpugcc_r_base.native replaced.
  ovl-gtrfix  <- exes/gcc-fix.strip.dom   (LPF stock + the df_insn_rescan fix)
  ovl-gtrpool <- exes/gcc-pool.strip.dom  (the fix + alloc-pool protected)
The two-native-extra overlay (ovl-gtr3st) makes a 32,147,976-byte fw_payload.bin, over the 26,000,000-byte kit cap.
Asserts exactly one member differs from ovl-gtr. Refuses existing output."""
import hashlib, os, shutil
H = '<hdd>/capstone'; X = f'{H}/nested/lpfports'; so = f'{H}/lpfkit-sc/ovl-gtr'
REL = 'stages/B5TL1-502.gcc_r/stage/bin/native/cpugcc_r_base.native'
h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
for name, exe in (('gtrfix', 'gcc-fix'), ('gtrpool', 'gcc-pool')):
    do = f'{X}/ovl-{name}'; assert not os.path.exists(do), do
    shutil.copytree(so, do, symlinks=True)
    new = f'{X}/exes/{exe}.strip.dom'; shutil.copyfile(new, f'{do}/{REL}'); os.chmod(f'{do}/{REL}', 0o755)
    diff = []; n = 0
    for root, dirs, files in os.walk(so):
        for f in files:
            a = os.path.join(root, f); r = os.path.relpath(a, so); c = os.path.join(do, r); n += 1
            if os.path.islink(a): ok = os.path.islink(c) and os.readlink(a) == os.readlink(c)
            else: ok = h(a) == h(c) and os.stat(a).st_mode == os.stat(c).st_mode
            if not ok: diff.append(r)
    assert diff == [REL] and h(f'{do}/{REL}') == h(new), diff
    print(f'ovl-{name}: {n} members, 1 differs: {REL} {h(so + "/" + REL)[:16]} -> {h(new)[:16]} ({exe})')
