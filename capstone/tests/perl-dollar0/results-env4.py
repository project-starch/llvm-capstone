#!/usr/bin/env python3
"""results-env4.py BOOTLOG [SPEC_TEST_OUT]: env4's readings from its twin capture. It decodes the in-band times.log,
test.out and test.err, and prints the scripts' (depth-1) own and descendants' CPU (v2: /proc/self/stat ticks, 100 per second), the share, the depth-2 perls,
the process count, and test.out against SPEC's. A capture with no times.log block exits 2."""
import base64, collections, gzip, hashlib, re, sys

raw = open(sys.argv[1], 'rb').read().decode(errors='replace').replace('\r', '')
FOREIGN = (re.compile(r'\[\s*\d+\.\d+\][^\n]*\n?'), re.compile(r'TRAPTEST: tick [0-9.]+\n?'))
for p in FOREIGN:
    raw = p.sub('', raw)


def block(name):
    m = re.search(rf'^@@SPEC-FILE native-times {re.escape(name)}\n(.*?)^@@SPEC-FILE-END', raw, re.S | re.M)
    return gzip.decompress(base64.b64decode(''.join(m.group(1).split()))) if m else None


tl = block('times.log')
if tl is None:
    print('ERROR no times.log block'); sys.exit(2)
for l in raw.splitlines():
    if l.startswith(('@@SPEC-END', '@@T3-SELFTEST', '@@T3-TESTOUT', '@@QSTEP-END')):
        print(l)
rows = []
for l in tl.decode(errors='replace').splitlines():
    f = l.split()
    if len(f) >= 8 and f[0] == 'T3T':
        v4 = len(f) >= 11 and f[8].lstrip('-').isdigit() and f[9].isdigit()   # v4 adds forks and wall (cs)
        rows.append(dict(d=int(f[1]), pid=int(f[2]), ppid=int(f[3]), u=float(f[4]) / 100, s=float(f[5]) / 100,
                         cu=float(f[6]) / 100, cs=float(f[7]) / 100, forks=int(f[8]) if v4 else None,
                         wall=int(f[9]) / 100 if v4 else None, name=l.split(None, 10 if v4 else 8)[-1]))
d1 = [r for r in rows if r['d'] == 1]
pids1 = {r['pid'] for r in d1}
forked = [r for r in d1 if r['ppid'] in pids1]          # a script's fork() copy: same depth, parent a script
scripts = [r for r in d1 if r['ppid'] not in pids1]
own = sum(r['u'] + r['s'] for r in scripts)
kids = sum(r['cu'] + r['cs'] for r in scripts)
if not rows:
    print('ERROR times.log holds no T3T line'); sys.exit(2)
print(f'lines {len(rows)}; depth counts {dict(sorted(collections.Counter(r["d"] for r in rows).items()))}; '
      f'scripts {len(scripts)} (distinct names {len({r["name"] for r in scripts})}); fork copies at depth 1 {len(forked)}')
print(f'scripts own CPU {own:.2f} s; their waited-for descendants {kids:.2f} s; share of descendants '
      f'{100 * kids / (own + kids):.2f} %')
top = sorted(scripts, key=lambda r: -(r['cu'] + r['cs']))[:12]
for r in top:
    print(f'  descendants {r["cu"] + r["cs"]:7.2f} s own {r["u"] + r["s"]:7.2f} s  {r["name"]}')
if scripts and scripts[0]['forks'] is not None:
    fk = [r for r in scripts if r['forks'] > 0]
    wall = sum(r['wall'] for r in scripts)
    print(f'v4: scripts wall {wall:.2f} s; scripts whose window saw a fork: {len(fk)}, forks {sum(r["forks"] for r in fk)}, '
          f'their wall {sum(r["wall"] for r in fk):.2f} s, their own CPU {sum(r["u"] + r["s"] for r in fk):.2f} s')
    for r in sorted(fk, key=lambda r: -r['wall'])[:20]:
        print(f'  forks {r["forks"]:3d} wall {r["wall"]:7.2f} s own {r["u"] + r["s"]:7.2f} s descendants '
              f'{r["cu"] + r["cs"]:5.2f} s  {r["name"]}')
d2 = [r for r in rows if r['d'] >= 2]
print(f'perls started below the scripts (depth >= 2): {len(d2)}, own CPU {sum(r["u"] + r["s"] for r in d2):.2f} s')
to = block('test.out')
if to is not None:
    h = hashlib.sha256(to).hexdigest()[:16]
    msg = f'test.out {h} {len(to)} B'
    if len(sys.argv) > 2:
        ref = open(sys.argv[2], 'rb').read()
        msg += '; EQUALS SPEC\'s' if ref == to else '; DIFFERS from SPEC\'s'
    print(msg)
    for l in to.decode(errors='replace').splitlines():
        if not l.rstrip().endswith(' ok') and l.strip() and not l.startswith('All tests'):
            print('  test.out:', l)
