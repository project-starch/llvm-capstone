#!/usr/bin/env python3
"""make-ovl-mk.py (nested lane, 2026-12-19; v2 adds mkS and mkH, single-stage overlays for the twin instruction count only): P2 of Table 3's perl (makerand) cell (PREREG-board-pl.md Amendment 2): two
overlays from CF-SC-LPF-ftsv's overlay (lpfports/ovl-ftsv, copied whole with symlinks), each stage's run.sh cut to its
command 0 (makerand, the stage's own bin/native) and stages.order set:
  mkA: B5TL1-500.perlbench_r (stock ba409ffa) then B5TL1P-500.perlbench_r (heads 2aeb893a)
  mkB: B5TL1P-500.perlbench_r (heads) then B5TL1-500.perlbench_r (stock)
The cut removes exactly the block from '@@SPEC-BEGIN $n run capstone-lifetimes 1' to its 'n=$((n+1))' and sets
'commands=1'; everything else in run.sh (env, copy, hash and in-band file blocks) is ftsv's. stages.bound: 3600 s each.
Asserts: no other file differs from ovl-ftsv. Refuses existing output."""
import filecmp, os, shutil, sys
X = '<hdd>/capstone/nested/lpfports'; S, P = 'B5TL1-500.perlbench_r', 'B5TL1P-500.perlbench_r'
ORD = {'mkA': [S, P], 'mkB': [P, S], 'mkS': [S], 'mkH': [P]}  # mkS/mkH (twin opcount only): one stage each
for k in sys.argv[1:] or ORD:
    do = f'{X}/mk/ovl-{k}'; assert not os.path.exists(do), do
    shutil.copytree(f'{X}/ovl-ftsv', do, symlinks=True)
    for st in (S, P):
        f = f'{do}/stages/{st}/stage/run.sh'; s = open(f).read()
        a = s.index('echo "@@SPEC-BEGIN $n run capstone-lifetimes 1"'); b = s.index('n=$((n+1))\n', a) + len('n=$((n+1))\n')
        cut = s[a:b]; assert 'test.pl' in cut and cut.count('@@SPEC-END') == 1, cut
        s = s[:a] + s[b:]; assert s.count('commands=2') == 1; s = s.replace('commands=2', 'commands=1')
        assert s.count('makerand.pl') == 1 and 'test.pl' not in s
        os.chmod(f, 0o755); open(f, 'w').write(s)
    open(f'{do}/stages.order', 'w').write(''.join(f'/stages/{st}\n' for st in ORD[k]))
    open(f'{do}/stages.bound', 'w').write(''.join(f'{st} 3600\n' for st in ORD[k]))
    d = filecmp.dircmp(f'{X}/ovl-ftsv', do)
    def walk(d, p=''):
        out = [os.path.join(p, x) for x in d.diff_files + d.left_only + d.right_only]
        for n, sd in d.subdirs.items(): out += walk(sd, os.path.join(p, n))
        return out
    diff = sorted(walk(d)); print(k, 'differs from ovl-ftsv in:', diff)
    assert set(diff) == {'stages.order', 'stages.bound', f'stages/{S}/stage/run.sh', f'stages/{P}/stage/run.sh'} - ({'stages.order'} if ORD[k] == [S, P] else set()), diff
