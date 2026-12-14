#!/usr/bin/env python3
# ccv-grade-selftest.py: ccv-grade.py on synthetic captures, built from its own tables (the vc4k image-sim vectors). Run
# it before the first real grade. Expected exits:
# - the good session (all 25 images) must read ALL PASS (exit 0);
# - each perturbation must MISS or VOID (exit 2), with the verdict line named for it;
# - an empty session must read NO DATA (exit 1).
import json, os, re, shutil, subprocess, sys, tempfile
K = os.path.dirname(os.path.abspath(__file__))
S = tempfile.mkdtemp(prefix='ccvg-')
G = open(os.path.join(K, 'ccv-grade.py')).read()
T = {}
exec(G[G.index('XV = {'):G.index('def read(')], {}, T)   # the grader's own tables, not a copy


def cap(vals):
    return "boot noise\nSR %016x\n" % len(vals) + "".join("SV %016x\n" % (v & (1 << 64) - 1) for v in vals)


def session(name, imgs):
    d = os.path.join(S, name); shutil.rmtree(d, ignore_errors=True)
    for i, (n, v) in enumerate(imgs, 1):
        os.makedirs(os.path.join(d, f"{i:02d}-{n}")); open(os.path.join(d, f"{i:02d}-{n}", "uart.txt"), "w").write(cap(v))
    r = subprocess.run([sys.executable, '-I', os.path.join(K, 'ccv-grade.py'), d], capture_output=True, text=True)
    return r.returncode, r.stdout


def cost(lay, n, tim, ck):
    nn = n + 1
    v = [0, int((41 if lay == 'c' else 47) * nn), int((0.004 if lay == 'c' else 1.13) * nn), int(2.267 * nn), 0, nn, 0, 0, 0,
         *([0x80000007, 0x80000008, 0x80000009] if lay == 'c' else [0x80000100, 0x80000200, 0x80000300]), 0x19, ck, 1]
    if tim:
        v[1] += 50000; v[3] += 100; v[4] = 16; v[6] = 30; v[7] = 30; v[8] = 3000
    return v


def main():
    e = json.load(open(os.path.join(K, '..', 'crevcost-bare-2026-11-28', 'expected-vectors.json')))
    good = [('sublet-life', [int(x, 16) for x in e['sublet-life']['vector']])]
    good += [(n, list(T['FOLD'][n])) for n in ('csmint-vm', 'csmint-vm-nc', 'csmint-pmp', 'b5b2-ldcexc2')]
    good += [('sstc-board', [0x600d, 0xd, 0x1])]
    good += [(n, list(T['XV'][n])) for n in ('crevx1', 'crevx2', 'crevx3', 'crevx4')]
    good += [(n, list(T['WV'][n])) for n in ('crevwin-w0', 'crevwin-w1', 'crevwin-w2', 'crevwin-w4', 'crevwin-w7')]
    for lay, n in (('c', 1000), ('s', 1000)):
        good.append((f'crevcost-{lay}1k', cost(lay, n, False, T['CK'][f'crevcost-{lay}1k'])))
    for n, k in ((100000, '100k'), (450000, '450k')):
        for tim in (False, True):
            for lay in ('c', 's'):
                good.append((f'crevcost-{lay}{k}{"-t" if tim else ""}', cost(lay, n, tim, T['CK'][f'crevcost-{lay}{k}'])))
    order = ['sublet-life', 'csmint-vm', 'csmint-vm-nc', 'csmint-pmp', 'b5b2-ldcexc2', 'sstc-board', 'crevx1', 'crevx2', 'crevx3',
             'crevx4', 'crevwin-w0', 'crevwin-w1', 'crevwin-w2', 'crevwin-w4', 'crevwin-w7', 'crevcost-c1k', 'crevcost-s1k',
             'crevcost-c100k', 'crevcost-s100k', 'crevcost-c100k-t', 'crevcost-s100k-t', 'crevcost-c450k', 'crevcost-s450k',
             'crevcost-c450k-t', 'crevcost-s450k-t']
    good = sorted(good, key=lambda x: order.index(x[0]))
    assert [n for n, _ in good] == order
    rc, out = session('good', good); print('GOOD rc', rc); print(out)
    idx = {n: i for i, (n, _) in enumerate(good)}
    cases = {
        'ctl-miss': lambda g: g[idx['sublet-life']][1].__setitem__(3, 0x18),
        'csmint-vm-value': lambda g: g[idx['csmint-vm']][1].__setitem__(4, 0x80003008),
        'csmint-pmp-value': lambda g: g[idx['csmint-pmp']][1].__setitem__(14, 0x3),
        'ldcexc2-wedge-shape': lambda g: g[idx['b5b2-ldcexc2']][1].__setitem__(1, 0x2),
        'sstc-bad': lambda g: g[idx['sstc-board']][1].__setitem__(0, 0xbad),
        'x1-checksum': lambda g: g[idx['crevx1']][1].__setitem__(13, 0x535c9b2521cadb6),
        'x4-ids': lambda g: g[idx['crevx4']][1].__setitem__(9, 0x800000d0),
        'w0-liveO': lambda g: g[idx['crevwin-w0']][1].__setitem__(11, 0x0),
        'w0-two-windows': lambda g: g[idx['crevwin-w0']][1].__setitem__(2, 0x2),
        'w7-other-stop': lambda g: g[idx['crevwin-w7']][1].__setitem__(5, 0x0),
        's100-oldpath-walks': lambda g: g[idx['crevcost-s100k']][1].__setitem__(2, 3 * 100001),
        's100-oldpath-ids': lambda g: g[idx['crevcost-s100k']][1].__setitem__(11, 0x800127ff),
        'c450-checksum': lambda g: g[idx['crevcost-c450k']][1].__setitem__(13, 0x1),
        'pair-450': lambda g: g[idx['crevcost-s450k-t']][1].__setitem__(13, 0x2),
        'timer-void': lambda g: g[idx['crevcost-c100k-t']][1].__setitem__(7, 0),
        'sr-short': lambda g: g.__setitem__(idx['crevx2'], ('crevx2', g[idx['crevx2']][1][:14])),
    }
    for k, mut in cases.items():
        g = [(a, list(b)) for a, b in good]; mut(g)
        rc, out = session(k, g)
        ls = out.splitlines()
        print(k, 'rc', rc, '| ' + ls[0] + ' | ' + ' / '.join(l for l in ls[1:] if l.startswith(('MISS', 'VOID', 'NO READING', 'CCV'))))
    d = os.path.join(S, 'good-failed-start'); shutil.copytree(os.path.join(S, 'good'), d)
    os.makedirs(os.path.join(d, '03-csmint-vm-nc.failed-start-1')); open(os.path.join(d, '03-csmint-vm-nc.failed-start-1', 'stderr.txt'), 'w').write('Timed out after 120s wait\n')
    r = subprocess.run([sys.executable, '-I', os.path.join(K, 'ccv-grade.py'), d], capture_output=True, text=True)
    print('good + a kept failed start rc', r.returncode, '|', ' / '.join(l for l in r.stdout.splitlines() if l.startswith(('NOTE', 'CCV'))))
    d = os.path.join(S, 'missing-rerun'); shutil.copytree(os.path.join(S, 'good'), d); shutil.rmtree(os.path.join(d, '03-csmint-vm-nc'))
    os.makedirs(os.path.join(d, '03-csmint-vm-nc.failed-start-1'))
    r = subprocess.run([sys.executable, '-I', os.path.join(K, 'ccv-grade.py'), d], capture_output=True, text=True)
    print('failed start, no rerun rc', r.returncode, '|', ' / '.join(l for l in r.stdout.splitlines() if l.startswith(('NOTE', 'CCV'))))
    os.makedirs(os.path.join(S, 'empty', '01-crevx1'), exist_ok=True)
    r = subprocess.run([sys.executable, '-I', os.path.join(K, 'ccv-grade.py'), os.path.join(S, 'empty')], capture_output=True, text=True)
    print('empty rc', r.returncode, r.stdout.strip().splitlines()[-1])


main()
