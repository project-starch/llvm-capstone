#!/usr/bin/env python3
"""Grade a crevcost-bare-2026-11-28 session from its raw uart captures against PREREG.md (rtl lane, 2026-11-30).

crevcost-grade.py <session dir>. The session dir holds NN-<image>/uart.txt (the board runner's layout).
Controls and fold-ins are graded exactly against expected-vectors.json; every crevcost image by the PREREG's E, B and P
rules; R positions are reported, with the cost per node. Exit 1 when no image could be read (no data is an error, not a
pass), 2 when any graded position misses or an image is VOID."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def read(path):
    try:
        t = open(path, errors="replace").read()
    except OSError:
        return None
    m = re.search(r"^SR ([0-9A-Fa-f]{16})", t, re.M)
    if not m:
        return None
    n = int(m.group(1), 16)
    sv = re.findall(r"^SV ([0-9A-Fa-f]{16})", t[m.end():], re.M)[:n]
    return n, [int(x, 16) for x in sv]


def f(k, n):
    p = max(32, (n + 1 + 255) // 256)
    return 256 + (k % p) * 256 + (k // p)


def ids(lay, n):
    if lay == 's':
        return [0x80000100, 0x80000000 | f(n, n), 0x80000000 | f(n - 1, n)]
    return [0x80000007, 0x80000000 | (7 + n), 0x80000000 | (6 + n)]


def parse(name):
    m = re.match(r"crevcost-([cs])(\d+)k(-t)?$", name)
    return (m.group(1), int(m.group(2)) * 1000, bool(m.group(3))) if m else None


CHECK1K = {"crevcost-c1k": 0x2d9d2bfa18d767f6, "crevcost-s1k": 0xb0960c49bc8df32f}


def grade_cc(name, v):
    lay, n, tim = parse(name)
    nn = n + 1
    miss = []
    def want(pos, ok, what):
        if not ok:
            miss.append(f"p{pos} {hex(v[pos - 1])} {what}")
    want(1, v[0] == 0, "cause != 0")
    want(13, v[12] == 0x19, "dead-o != 0x19")
    want(15, v[14] == 1, "M traps != 1")
    for i, x in enumerate(ids(lay, n)):
        want(10 + i, v[9 + i] == x, f"id != {hex(x)}")
    if not tim:
        for p in (5, 7, 8, 9):
            want(p, v[p - 1] == 0, "!= 0 without the timer")
        want(4, 4.07 * nn <= v[3] <= 4.09 * nn, "accesses outside [4.07 n, 4.09 n]")
    else:
        want(4, 4.07 * nn <= v[3] <= 4.25 * nn, "accesses outside [4.07 n, 4.25 n]")
        want(5, 1 <= v[4] <= v[7], "replays not in [1, p8]")
    if lay == 'c':
        want(3, v[2] <= 0.02 * nn, "contiguous walks > 0.02 n")
    else:
        want(3, 2.8 * nn <= v[2] <= 3.2 * nn, "scattered walks outside [2.8 n, 3.2 n]")
    if name in CHECK1K:
        want(14, v[13] == CHECK1K[name], f"checksum != {hex(CHECK1K[name])}")
    void = tim and v[7] == 0
    cost = (v[1] - (v[8] if tim else 0)) / nn
    rep = f"cycles {v[1]} per-node {cost:.1f} walks {v[2]} ({v[2] / nn:.3f}/n) acc {v[3]} ({v[3] / nn:.3f}/n) l1d {v[5]}"
    if tim:
        rep += f" replays {v[4]} traps {v[6]} at-site {v[7]} handler {v[8]}"
    return miss, void, rep, v[13]


def main():
    d = sys.argv[1]
    exp = json.load(open(os.path.join(HERE, "expected-vectors.json")))
    dirs = sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x)) and re.match(r"\d\d-", x))
    read_any, bad, sums = False, 0, {}
    for x in dirs:
        name = x[3:]
        r = read(os.path.join(d, x, "uart.txt"))
        if r is None:
            print(f"NO READING {name}"); bad += 1; continue
        read_any = True
        n, v = r
        if name in exp:
            e = exp[name]
            if n != e["sr"]:
                print(f"VOID IMAGE {name}: SR {n} want {e['sr']}"); bad += 1; continue
            m = [(i + 1, hex(v[i]), e["vector"][i]) for i, c in enumerate(e["classes"]) if c == "E" and hex(v[i]) != e["vector"][i]]
            print(f"{'EXACT' if not m else 'MISS '} {name}{'' if not m else ' ' + str(m)}")
            bad += bool(m)
        elif parse(name):
            if n != 15:
                print(f"VOID IMAGE {name}: SR {n} want 15"); bad += 1; continue
            m, void, rep, ck = grade_cc(name, v)
            sums[name] = ck
            tag = "VOID " if void else ("PASS " if not m else "MISS ")
            print(f"{tag} {name}: {rep}{'' if not m else ' MISSES ' + str(m)}")
            bad += bool(m) or void
        else:
            print(f"UNKNOWN IMAGE {name}"); bad += 1
    for a in sorted(sums):
        if a.endswith("-t") and a[:-2] in sums:
            eq = sums[a] == sums[a[:-2]]
            print(f"{'PAIR ' if eq else 'MISS '} p14 {a} {'==' if eq else '!='} {a[:-2]} ({hex(sums[a])} / {hex(sums[a[:-2]])})")
            bad += not eq
    if not read_any:
        print("NO DATA: no image could be read in", d); sys.exit(1)
    print(f"CREVCOST-GRADE: {'ALL PASS' if not bad else str(bad) + ' failing'} over {len(dirs)} images")
    sys.exit(2 if bad else 0)


main()
