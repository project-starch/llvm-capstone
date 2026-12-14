"""kit-images-ccv.py KITDIR N : the images of crevcost-vc4k-2026-12-14 in PREREG.md's boot-order table, each checked before
any board call. The row's sha16 and rec must equal the image's SHA256SUMS line, the .bin's own sha256 and the .rec. The kit
holds no images of its own: every image is another kit's, byte-identical (the table names which). Exactly N rows, numbered 1..N,
in the order below. Prints NN-name:path (path without .bin/.rec), one per row; exits non-zero on any mismatch."""
import hashlib, os, re, sys
k, n = sys.argv[1], int(sys.argv[2])
CC, CX, LF = 'crevcost-bare-2026-11-28', 'crevoke-sstc-exp-2026-12-01', 'b5b2-ldcfix-bare-2026-11-25'
ORDER = [('sublet-life', CC), ('csmint-vm', CC), ('csmint-vm-nc', CC), ('csmint-pmp', CC), ('b5b2-ldcexc2', LF),
         ('sstc-board', CX), ('crevx1', CX), ('crevx2', CX), ('crevx3', CX), ('crevx4', CX),
         ('crevwin-w0', CX), ('crevwin-w1', CX), ('crevwin-w2', CX), ('crevwin-w4', CX), ('crevwin-w7', CX),
         ('crevcost-c1k', CC), ('crevcost-s1k', CC), ('crevcost-c100k', CC), ('crevcost-s100k', CC),
         ('crevcost-c100k-t', CC), ('crevcost-s100k-t', CC), ('crevcost-c450k', CC), ('crevcost-s450k', CC),
         ('crevcost-c450k-t', CC), ('crevcost-s450k-t', CC)]
pre = open(os.path.join(k, 'PREREG.md')).read()
rows = re.findall(r'^\| (\d+) \| ([\w-]+)[^|]* \| ([\w-]+) \| ([0-9a-f]{16}) \| ([0-9a-f]{8}) \| (\d+) \|$', pre, re.M)
if len(rows) != len(ORDER): sys.exit(f'PREREG table has {len(rows)} rows, not {len(ORDER)}')
if [(r[1], r[2]) for r in rows] != ORDER: sys.exit(f'table order/sources {[(r[1], r[2]) for r in rows]}')
if n != len(ORDER): sys.exit(f'N={n}, the table has {len(ORDER)}')
root = os.path.dirname(os.path.abspath(k))
def sums(d): return dict(reversed(l.split()) for l in open(os.path.join(d, 'SHA256SUMS')) if l.strip())
for i, (num, name, src, sha16, rec, sr) in enumerate(rows, 1):
    if int(num) != i: sys.exit(f'row {i} is numbered {num}')
    d = os.path.join(root, src, 'images'); p = os.path.join(d, name)
    full = sums(d).get(f'{name}.bin') or sys.exit(f'{name}.bin not in {d}/SHA256SUMS')
    got = hashlib.sha256(open(p + '.bin', 'rb').read()).hexdigest()
    if got != full or not full.startswith(sha16): sys.exit(f'{name}: .bin {got[:16]}, SHA256SUMS {full[:16]}, table {sha16}')
    r = open(p + '.rec').read().strip().lower().removeprefix('0x')
    if r != rec: sys.exit(f'{name}: .rec {r}, table {rec}')
    print(f'{i:02d}-{name}:{p}')
