#!/usr/bin/env python3
"""make-ovl.py (nested lane, 2026-12-11): the two-stage-plus overlays for runtime's CF-SC-LPF-gtrpool and CF-SC-LPF-ftsv.
Each is lpfkit-sc's Full overlay (ovl-gtr, ovl-ft-cf; the images CF-SC-LPF-gtr and CF-SC-LPF-ft), copied whole, with
the stock stage left as it is and the port stage(s) added after it in /stages.order:
  gtrpool: B5TL1-502.gcc_r (LPF stock, f4177e47) -> B5TL1F-502.gcc_r (gcc-fix) -> B5TL1P-502.gcc_r (gcc-pool)
  ftsv:    B5TL1-500.perlbench_r (LPF stock, ba409ffa) -> B5TL1P-500.perlbench_r (perl-heads)
A port stage is the stock stage with only bin/native/<image> replaced. gcc's in/ is copied; perl's in/ and natperl are
symlinks to the stock stage's (run.sh copies "$S/in/." and runs "$S/natperl", both of which resolve through a link),
to keep the image under the 26,000,000-byte kit cap. stages.bound gives each port stage its stock stage's bound.
Asserts: every file of the source overlay is unchanged apart from stages.order and stages.bound. Refuses existing output."""
import hashlib, json, os, shutil, sys
H = '<hdd>/capstone'; X = f'{H}/nested/lpfports'; K = f'{H}/lpfkit-sc'
h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
KITS = {'gtrpool': ('ovl-gtr', '502.gcc_r', 'cpugcc_r_base.native', [('B5TL1F', 'gcc-fix'), ('B5TL1P', 'gcc-pool')], False),
        'ftsv': ('ovl-ft-cf', '500.perlbench_r', 'perlbench_r_base.native', [('B5TL1P', 'perl-heads')], True)}
for kit in sys.argv[1:] or KITS:
    src, bench, img, ports, link = KITS[kit]
    so, do = f'{K}/{src}', f'{X}/ovl-{kit}'
    assert not os.path.exists(do), do
    shutil.copytree(so, do, symlinks=True)
    st = f'B5TL1-{bench}'; sd = f'{do}/stages/{st}'
    assert open(f'{do}/stages.order').read() == f'/stages/{st}\n'
    b = [l.split() for l in open(f'{do}/stages.bound').read().splitlines() if l.strip()]
    assert len(b) == 1 and b[0][0] == st; bound = b[0][1]
    order, bounds = [f'/stages/{st}'], [f'{st} {bound}']
    for arm, exe in ports:
        n = f'{arm}-{bench}'; d = f'{do}/stages/{n}'
        os.makedirs(f'{d}/stage/bin/native')
        for f in os.listdir(f'{sd}/stage'):
            if f == 'bin': continue
            if link and f in ('in', 'natperl'): os.symlink(f'/stages/{st}/stage/{f}', f'{d}/stage/{f}')
            elif os.path.isdir(f'{sd}/stage/{f}'): shutil.copytree(f'{sd}/stage/{f}', f'{d}/stage/{f}', symlinks=True)
            else: shutil.copy2(f'{sd}/stage/{f}', f'{d}/stage/{f}')
        assert os.listdir(f'{sd}/stage/bin/native') == [img], os.listdir(f'{sd}/stage/bin/native')
        new = f'{X}/exes/{exe}.strip.dom'
        shutil.copyfile(new, f'{d}/stage/bin/native/{img}'); os.chmod(f'{d}/stage/bin/native/{img}', 0o755)
        if os.path.exists(f'{sd}/plan.json'):
            p = json.load(open(f'{sd}/plan.json'))
            p['b5b2_arm'] = arm
            p['lpfport'] = {'image': exe, 'image_sha256': h(new), 'stock_image_sha256': h(f'{sd}/stage/bin/native/{img}'),
                            'built_by': f'{X}/build-natives.sh', 'overlay_from': so}
            json.dump(p, open(f'{d}/plan.json', 'w'), indent=1)
        order.append(f'/stages/{n}'); bounds.append(f'{n} {bound}')
        print(f'{kit}: stage {n} image {exe} {h(new)[:16]} (stock {h(sd + "/stage/bin/native/" + img)[:16]})')
    open(f'{do}/stages.order', 'w').write('\n'.join(order) + '\n')
    open(f'{do}/stages.bound', 'w').write('\n'.join(bounds) + '\n')
    # every source file unchanged apart from the two lists
    bad = []
    for root, dirs, files in os.walk(so):
        for f in files + [x for x in dirs if os.path.islink(os.path.join(root, x))]:
            a = os.path.join(root, f); r = os.path.relpath(a, so); c = os.path.join(do, r)
            if r in ('stages.order', 'stages.bound'): continue
            same = (os.path.islink(a) and os.path.islink(c) and os.readlink(a) == os.readlink(c)) or \
                   (not os.path.islink(a) and os.path.isfile(c) and h(a) == h(c) and os.stat(a).st_mode == os.stat(c).st_mode)
            if not same: bad.append(r)
    assert not bad, bad[:5]
    print(f'{kit}: order {order}; bounds {bounds}; source overlay files unchanged apart from the two lists')
