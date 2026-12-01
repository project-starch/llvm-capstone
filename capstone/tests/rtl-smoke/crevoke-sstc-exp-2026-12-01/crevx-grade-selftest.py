#!/usr/bin/env python3
# crevx-grade-selftest.py: the grader on synthetic captures, built from this kit's image-sim vectors. Run it before
# the first real grade. Expected exits:
# - the good session must PASS (exit 0);
# - each perturbation must MISS or VOID (exit 2), with the verdict line named for it;
# - an empty session must read NO DATA (exit 1).
import json, os, shutil, subprocess, sys, tempfile
K = os.path.dirname(os.path.abspath(__file__))
S = tempfile.mkdtemp(prefix='cxg-')


def cap(vals):
    return "boot noise\nSR %016x\n" % len(vals) + "".join("SV %016x\n" % (v & (1 << 64) - 1) for v in vals)


def session(name, imgs, pre=None):
    d = os.path.join(S, name); shutil.rmtree(d, ignore_errors=True)
    for i, (n, v) in enumerate(imgs, 1):
        os.makedirs(os.path.join(d, f"{i:02d}-{n}")); open(os.path.join(d, f"{i:02d}-{n}", "uart.txt"), "w").write(cap(v))
    extra = []
    if pre is not None:
        open(os.path.join(d, 'pre.txt'), 'w').write(cap(pre)); extra = [os.path.join(d, 'pre.txt')]
    r = subprocess.run([sys.executable, '-I', os.path.join(K, 'crevx-grade.py'), d] + extra, capture_output=True, text=True)
    return r.returncode, r.stdout


def main():
    e = json.load(open(os.path.join(K, '..', 'crevcost-bare-2026-11-28', 'expected-vectors.json')))
    ctl = ('sublet-life', [int(x, 16) for x in e['sublet-life']['vector']])
    sstc = ('sstc-board', [0x600d, 0xd, 0x2])
    x = [('crevx1', [0x1d, 0xfd1, 0x1, 0x91, 0x0, 0x1, 0x0, 0x0, 0x0, 0x80000094, 0x80000095, 0x80000096, 0x0, 0x535c9b2521cadb5, 0x1]),
         ('crevx2', [0x1d, 0xfd1, 0x1, 0x90, 0x0, 0x1, 0x0, 0x0, 0x0, 0x80000094, 0x80000095, 0x80000096, 0x0, 0x535c9b2521cac97, 0x1]),
         ('crevx3', [0x1d, 0x1072, 0x2, 0x91, 0x0, 0x2, 0x0, 0x0, 0x0, 0x80000094, 0x80000095, 0x80000096, 0x0, 0x535c9b2521c8b89, 0x1]),
         ('crevx4', [0x1d, 0x11c, 0x1, 0x10, 0x0, 0x1, 0x0, 0x0, 0x0, 0xd0, 0xd1, 0xd2, 0x0, 0x915a34c62d5ffeac, 0x1])]
    w = [('crevwin-w0', [0x0, 0x1, 0x1, 0x0, 0x0, 0x0, 0x0, 0x6, 0x186b000006ba48, 0x1, 0x1, 0x19, 0x19, 0x19, 0x19, 0x18, 0x18, 0x18, 0x0, 0x0, 0x7]),
         ('crevwin-w7', [0x0, 0x1, 0x1, 0x0, 0x0, 0x19, 0x19, 0x6, 0x186b000006ba48, 0x1, 0x1, 0x19, 0x19, 0x19, 0x19, 0x19, 0x18, 0x18, 0x0, 0x0, 0x9])]
    # exkit1 / exkit3 image sims on eb0eed044; the -t twins and 450k rows are synthetic, in band
    c1k = [0x0, 0x1034a, 0x0, 0x8e5, 0x0, 0x2, 0x0, 0x0, 0x0, 0x80000007, 0x80000008, 0x80000009, 0x19, 0xb77fa93c5df4673f, 0x1]
    s1k = [0x0, 0x1c80f, 0x423, 0x8e5, 0x0, 0x348, 0x0, 0x0, 0x0, 0x80000100, 0x80000200, 0x80000300, 0x19, 0x2dba475a39a09af7, 0x1]
    c100 = [0x0, 0xb79a5a, 0x18f, 0x37575, 0x0, 0x18214, 0x0, 0x0, 0x0, 0x80000007, 0x80000008, 0x80000009, 0x19, 0xc88f880d32cb97b5, 0x1]
    s100 = [0x0, 0xbf1892, 0x1b89b, 0x37575, 0x0, 0x182e1, 0x0, 0x0, 0x0, 0x80000100, 0x80000200, 0x80000300, 0x19, 0x1c53590c08cecfb6, 0x1]
    s100t = list(s100); s100t[1] += 200000; s100t[3] += 3000; s100t[4] = 20; s100t[6] = 25; s100t[7] = 25; s100t[8] = 30000
    n4 = 450001
    s450 = [0, 26000000, int(1.15 * n4), int(2.267 * n4), 0, 2000000, 0, 0, 0, 0x80000100, 0x80000200, 0x80000300, 0x19, 0xabcd, 1]
    good = [ctl, sstc] + x + w + [('crevcost-c1k', c1k), ('crevcost-s1k', s1k), ('crevcost-c100k', c100),
                                  ('crevcost-s100k', s100), ('crevcost-s100k-t', s100t), ('crevcost-s450k', s450)]
    rc, out = session('good', good, pre=[0xbad, 0x9, 0x1]); print('GOOD rc', rc); print(out)
    rc, out = session('good-nopre', good); print('GOOD without the pre-flash capture rc', rc, '|', out.splitlines()[0], '|', out.splitlines()[-1])
    rc, out = session('pre-passes', good, pre=[0x600d, 0xd, 0x2])
    print('pre-passes rc', rc, '| ' + out.splitlines()[0] + ' | ' + ' / '.join(l for l in out.splitlines()[1:] if l.startswith(('MISS', 'CREVX'))))
    idx = {n: i for i, (n, _) in enumerate(good)}
    cases = {
        'ctl-miss': lambda g: g[idx['sublet-life']][1].__setitem__(3, 0x18),
        'sstc-bad': lambda g: g[idx['sstc-board']][1].__setitem__(0, 0xbad),
        'x1-checksum': lambda g: g[idx['crevx1']][1].__setitem__(13, 0x535c9b2521cadb6),
        'x4-ids': lambda g: g[idx['crevx4']][1].__setitem__(9, 0x800000d0),
        'w0-liveO': lambda g: g[idx['crevwin-w0']][1].__setitem__(11, 0x0),
        'w7-p16-live': lambda g: g[idx['crevwin-w7']][1].__setitem__(15, 0x0),
        'w0-two-windows': lambda g: g[idx['crevwin-w0']][1].__setitem__(2, 0x2),
        'w7-other-stop': lambda g: g[idx['crevwin-w7']][1].__setitem__(5, 0x0),
        's100-oldpath-walks': lambda g: g[idx['crevcost-s100k']][1].__setitem__(2, 3 * 100001),
        's100-oldpath-ids': lambda g: g[idx['crevcost-s100k']][1].__setitem__(11, 0x800127ff),
        'c100-checksum': lambda g: g[idx['crevcost-c100k']][1].__setitem__(13, 0x1),
        'pair': lambda g: g[idx['crevcost-s100k-t']][1].__setitem__(13, 0x2),
        'timer-void': lambda g: g[idx['crevcost-s100k-t']][1].__setitem__(7, 0),
        'sr-short': lambda g: g.__setitem__(idx['crevx2'], ('crevx2', g[idx['crevx2']][1][:14])),
    }
    for k, mut in cases.items():
        g = [(a, list(b)) for a, b in good]; mut(g)
        rc, out = session(k, g, pre=[0xbad, 0x9, 0x1])
        ls = out.splitlines()
        print(k, 'rc', rc, '| ' + ls[0] + ' | ' + ' / '.join(l for l in ls[1:] if l.startswith(('MISS', 'VOID', 'NO READING', 'CREVX'))))
    os.makedirs(os.path.join(S, 'empty', '01-crevx1'), exist_ok=True)
    r = subprocess.run([sys.executable, '-I', os.path.join(K, 'crevx-grade.py'), os.path.join(S, 'empty')], capture_output=True, text=True)
    print('empty rc', r.returncode, r.stdout.strip().splitlines()[-1])


main()
