#!/usr/bin/env python3
"""pstat-read.py UART: per-stage kernel accounting of a tlbhpm capture, from the '@@PSTAT <label> <key> <values>' lines /pstat prints
before stage0 and after stage1. Prints the tick-sampled user/system/irq/idle seconds (HZ 100 accounting, USER_HZ 100), forks and
page faults. Exits 1 (NO DATA) when a stage has no pair or a key is missing; never prints a zero for an absent line."""
import re, sys
t = open(sys.argv[1], errors='replace').read(); d = {}
for lab, k, v in re.findall(r'@@PSTAT (stage[01]-\S+) (\S+) ([\d ]+)', t): d.setdefault(lab, {})[k] = [int(x) for x in v.split()]
st = [l[7:] for l in d if l.startswith('stage0-')]; bad = 0
if not st: print('NO DATA: no @@PSTAT stage0 line'); sys.exit(1)
for s in st:
    a, b = d['stage0-' + s], d.get('stage1-' + s)
    if not b or any(k not in x for x in (a, b) for k in ('cpu', 'processes', 'pgfault')):
        print('NO DATA', s); bad = 1; continue
    c = [(y - x) / 100 for x, y in zip(a['cpu'], b['cpu'])]; busy = sum(c[:3]) + sum(c[5:7])
    print(f"  {s}: user {c[0] + c[1]:.2f} s system {c[2]:.2f} s irq+softirq {c[5] + c[6]:.2f} s idle {c[3] + c[4]:.2f} s | system share of busy {100 * c[2] / busy if busy else float('nan'):.3f} % | "
          f"forks {b['processes'][0] - a['processes'][0]} faults {b['pgfault'][0] - a['pgfault'][0]} ctxt {b['ctxt'][0] - a['ctxt'][0] if 'ctxt' in a and 'ctxt' in b else 'absent'}")
sys.exit(bad)
