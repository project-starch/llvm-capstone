#!/usr/bin/env python3
"""check-images.py (nested lane, 2026-12-11): lpfkit-sc's own checks on the port images, against each one's lpfkit-sc base:
'rv64imafdc_sstc' in fw_payload.bin (the _sstc DTB); the merged initramfs (base + overlay cpio) compared member by member
(name, mode, content) with the base image's; every differing or added member listed. Exit 1 on any unexpected member."""
import hashlib, os, sys
H = '<hdd>/capstone'; X = f'{H}/nested/lpfports'; K = f'{H}/lpfkit-sc'
def cpio(p):
    b = open(p, 'rb').read(); i = 0; m = {}
    while i < len(b):
        while i < len(b) and b[i] == 0: i += 1   # padding after a trailer
        if i >= len(b): break
        assert b[i:i+6] in (b'070701', b'070702'), (p, i)
        f = [int(b[i+6+8*k:i+14+8*k], 16) for k in range(13)]
        mode, fs, ns = f[1], f[6], f[11]
        name = b[i+110:i+110+ns-1].decode(); j = (i + 110 + ns + 3) & ~3
        data = b[j:j+fs]; i = (j + fs + 3) & ~3
        if name == 'TRAILER!!!': continue      # two archives concatenated: each has a trailer
        m[name] = (mode, hashlib.sha256(data).hexdigest())   # a later member replaces an earlier one, as the kernel's unpack does
    return m
EXP = {'gtrfix': ('CF-SC-LPF-gtr', {'stages/B5TL1-502.gcc_r/stage/bin/native/cpugcc_r_base.native'}),
       'gtrpool': ('CF-SC-LPF-gtr', {'stages/B5TL1-502.gcc_r/stage/bin/native/cpugcc_r_base.native'}),
       'ftsv': ('CF-SC-LPF-ft', {'stages.order', 'stages.bound', 'stages/B5TL1P-500.perlbench_r'})}
bad = 0
for g, (base, ok) in EXP.items():
    fw = open(f'{X}/CF-SC-LPF-{g}/fw_payload.bin', 'rb').read()
    a, b = cpio(f'{K}/{base}/initramfs.cpio'), cpio(f'{X}/CF-SC-LPF-{g}/initramfs.cpio')
    diff = sorted(n for n in set(a) | set(b) if a.get(n) != b.get(n))
    unexp = [n for n in diff if not any(n == o or n.startswith(o + '/') for o in ok)]
    removed = [n for n in diff if n not in b]
    print(f'CF-SC-LPF-{g}: sha256 {hashlib.sha256(fw).hexdigest()} bytes {len(fw)} sstc={fw.count(b"rv64imafdc_sstc")}; '
          f'initramfs {len(b)} members vs {base} {len(a)}: {len(diff)} differ or added, unexpected {len(unexp)}, removed {len(removed)}')
    for n in diff: print(f'   {"ADDED  " if n not in a else "DIFFERS"} {n} {b[n][1][:16] if n in b else "-"} (base {a[n][1][:16] if n in a else "-"})')
    if unexp or removed or not fw.count(b'rv64imafdc_sstc'): bad += 1; print('   UNEXPECTED', unexp, removed)
sys.exit(1 if bad else 0)
