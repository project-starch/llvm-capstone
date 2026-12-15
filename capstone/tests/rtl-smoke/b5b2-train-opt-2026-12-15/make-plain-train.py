#!/usr/bin/env python3
"""make-plain-train.py OUT: the Optimized SPEC train campaign's Plain overlays (runtime lane, 2026-12-15).

Each overlay is the Dec-1 train kit's Plain overlay ($CAPSTONE_HDD/trainlb/ovl/PLM-<stage>, b5b2-train-2026-12-01) with
exactly one change: stages.bound gets the campaign's bound for its stage (the Dec-1 bounds were below P1's measured train
times). Asserted: the Plain native is the MANIFEST's plain-matched image (sha256), /init runs plain-smoke, and every
other file is byte-identical to the Dec-1 overlay. The CF/CS overlays (compiler lane, lpftrain) carry the same bounds.
Refuses an existing OUT/<overlay>."""
import hashlib, json, os, shutil, sys
H = os.environ['CAPSTONE_HDD']
SRC = f'{H}/trainlb/ovl'
MAN = f'{H}/c4/plain/plain-stages/MANIFEST.json'
BOUND = {'500.perlbench_r-train-native': 135000, '505.mcf_r-train-native': 140000, '519.lbm_r-train-native': 70000,
         '525.x264_r-train-native': 108000, '538.imagick_r-train-native': 100000, '544.nab_r-train-native': 150000,
         '557.xz_r-train-c0-native': 40000, '557.xz_r-train-c1-native': 30000}
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
tree = lambda d: {os.path.relpath(os.path.join(r, f), d): sha(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs}
def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    nat = {s['bench']: s['images'][0] for s in json.load(open(MAN))['stages'] if s['arm'] == 'plain-matched'}
    for st, b in BOUND.items():
        src, dst = f'{SRC}/PLM-{st}', f'{out}/PLM-{st}'
        if os.path.exists(dst): sys.exit(f'{dst} exists')
        shutil.copytree(src, dst, symlinks=True)
        bench = st.split('-train')[0]; im = nat[bench]
        n = f'{dst}/stages/PLM-{st}/stage/bin/native/{im["name"]}'
        if sha(n) != im['sha256']: sys.exit(f'{st}: native {sha(n)[:16]} is not the MANIFEST {im["sha256"][:16]}')
        if 'plain-smoke . && ./plain-smoke' not in open(f'{dst}/init').read() or os.path.exists(f'{dst}/smoke.dom'):
            sys.exit(f'{st}: init does not run plain-smoke')
        old = open(f'{dst}/stages.bound').read()
        if old.split()[0] != f'PLM-{st}' or len(old.split()) != 2: sys.exit(f'{st}: unexpected stages.bound {old!r}')
        open(f'{dst}/stages.bound', 'w').write(f'PLM-{st} {b}\n')
        a, c = tree(src), tree(dst)
        diff = sorted(k for k in set(a) | set(c) if a.get(k) != c.get(k))
        if diff != (['stages.bound'] if int(old.split()[1]) != b else []): sys.exit(f'{st}: differences {diff[:5]}')
        with open(f'{dst}.manifest', 'w') as fo:
            for k in sorted(c): fo.write(f'{c[k]}  {k}\n')
        print(f'PLM-{st}: {len(c)} files, native {im["sha256"][:16]}, bound {old.split()[1]} -> {b}')
main()
