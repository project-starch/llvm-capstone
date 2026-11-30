#!/usr/bin/env python3
# crevcost-grade-selftest.py: the grader on synthetic captures -- a good session must PASS (exit 0), each perturbation
# must MISS or VOID (exit 2), an empty session must read NO DATA (exit 1). Run before the first real grade.
import json, os, shutil, subprocess, sys
K = os.path.dirname(os.path.abspath(__file__))
import tempfile
S = tempfile.mkdtemp(prefix='ccg-')
def cap(vals):
    return "boot noise\nSR %016x\n" % len(vals) + "".join("SV %016x\n" % (v & (1 << 64) - 1) for v in vals)
def session(name, imgs):
    d = os.path.join(S, name); shutil.rmtree(d, ignore_errors=True)
    for i, (n, v) in enumerate(imgs, 1):
        os.makedirs(os.path.join(d, f"{i:02d}-{n}")); open(os.path.join(d, f"{i:02d}-{n}", "uart.txt"), "w").write(cap(v))
    r = subprocess.run([sys.executable, '-I', os.path.join(K, 'crevcost-grade.py'), d], capture_output=True, text=True)
    return r.returncode, r.stdout
def main():
    e = json.load(open(os.path.join(K, 'expected-vectors.json')))
    ctl = [(n, [int(x, 16) for x in e[n]['vector']]) for n in ('sublet-life', 'csmint-vm', 'csmint-vm-nc', 'csmint-pmp', 'b5b2-ldcexc2')]
    c1k = [0x0, 0x112d8, 0x0, 0xff6, 0x0, 0x2, 0, 0, 0, 0x80000007, 0x800003ef, 0x800003ee, 0x19, 0x2d9d2bfa18d767f6, 1]
    s1k = [0x0, 0x33ceb, 0xba5, 0xff6, 0x0, 0xa93, 0, 0, 0, 0x80000100, 0x8000091f, 0x8000081f, 0x19, 0xb0960c49bc8df32f, 1]
    n = 100001
    c100 = [0, 9000000, 400, int(4.08 * n), 0, 500000, 0, 0, 0, 0x80000007, 0x800186a7, 0x800186a6, 0x19, 0x1234, 1]
    c100t = [0, 9100000, 450, int(4.10 * n), 30, 500100, 40, 40, 9000, 0x80000007, 0x800186a7, 0x800186a6, 0x19, 0x1234, 1]
    s100 = [0, 20000000, int(3.0 * n), int(4.08 * n), 0, 700000, 0, 0, 0, 0x80000100, 0x800128ff, 0x800127ff, 0x19, 0x5678, 1]
    good = ctl + [('crevcost-c1k', c1k), ('crevcost-s1k', s1k), ('crevcost-c100k', c100), ('crevcost-c100k-t', c100t), ('crevcost-s100k', s100)]
    rc, out = session('good', good); print('GOOD rc', rc); print(out)
    cases = {
        'bad-id': lambda g: g[7][1].__setitem__(10, 0x800186a8),
        'bad-csmint': lambda g: g[1][1].__setitem__(3, 0xe),
        'bad-pair': lambda g: g[8][1].__setitem__(13, 0x9999),
        'bad-scatter': lambda g: g[9][1].__setitem__(2, 1000),
        'void-timer': lambda g: g[8][1].__setitem__(7, 0),
    }
    for k, mut in cases.items():
        g = [(a, list(b)) for a, b in good]; mut(g)
        rc, out = session(k, g)
        print(k, 'rc', rc, '| ' + ' / '.join(l for l in out.splitlines() if l.startswith(('MISS', 'VOID', 'CREVCOST'))))
    shutil.rmtree(os.path.join(S, 'empty'), ignore_errors=True); os.makedirs(os.path.join(S, 'empty', '01-crevcost-c1k'))
    r = subprocess.run([sys.executable, '-I', os.path.join(K, 'crevcost-grade.py'), os.path.join(S, 'empty')], capture_output=True, text=True)
    print('empty rc', r.returncode, r.stdout.strip().splitlines()[-1])
main()
