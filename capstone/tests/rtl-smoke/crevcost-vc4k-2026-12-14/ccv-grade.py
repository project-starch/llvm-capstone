#!/usr/bin/env python3
"""Grade a crevcost-vc4k-2026-12-14 session (vc4k e4040462f) from its raw uart captures against PREREG.md (rtl lane, 2026-12-14).
Derived from crevoke-sstc-exp-2026-12-01/crevx-grade.py: the same rules, plus the fold-ins graded exactly, the 450k checksums
exact, and the cost compared with both earlier seals (b42c8c644 and eb0eed044).

ccv-grade.py <session dir> [<ignored>]. The session dir holds NN-<image>/uart.txt (the board runner's layout).

Grading:
- The control (#1, sublet-life) is graded exactly, from crevcost-bare-2026-11-28's expected-vectors.json. If it
  misses, the boot is VOID.
- The fold-ins (csmint-vm, csmint-vm-nc, csmint-pmp, b5b2-ldcexc2) are graded exactly against FOLD below (the vc4k image
  sims; PREREG.md says where they equal the earlier kits' vectors).
- sstc-board: p1 0x600d and p2 0xd exact; p3 in [0, 63]. It is a functional gate.
- The functional gates are graded by the PREREG's E rules: crevx1-4 (corrupt-pointer arms) and crevwin-w* (window
  arms). A miss there voids every crevcost reading. A window arm whose p3 is not 1 is VOID for that arm only.
- crevcost images: E, B and P rules. R positions are reported, with the cost per node beside b42c8c644's silicon.

Exit status:
- 0: all pass.
- 1: no image could be read. No data is an error, not a pass.
- 2: any graded position misses, the control misses, or an image is VOID.

When the functional gates miss, the output's first verdict line says so."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
CCKIT = os.path.join(HERE, "..", "crevcost-bare-2026-11-28", "expected-vectors.json")

# Image sims on e4040462f (nbfns-wt .sup/ccv1; PREREG.md). Classes: E exact, R recorded.
XV = {
    "crevx1": [0x1d, 0xf67, 0x1, 0x91, 0x0, 0x1, 0x0, 0x0, 0x0, 0x80000094, 0x80000095, 0x80000096, 0x0, 0x535c9b2521cadb5, 0x1],
    "crevx2": [0x1d, 0xf67, 0x1, 0x90, 0x0, 0x1, 0x0, 0x0, 0x0, 0x80000094, 0x80000095, 0x80000096, 0x0, 0x535c9b2521cac97, 0x1],
    "crevx3": [0x1d, 0x1006, 0x2, 0x91, 0x0, 0x2, 0x0, 0x0, 0x0, 0x80000094, 0x80000095, 0x80000096, 0x0, 0x535c9b2521c8b89, 0x1],
    "crevx4": [0x1d, 0x13b, 0x1, 0x10, 0x0, 0x1, 0x0, 0x0, 0x0, 0xd0, 0xd1, 0xd2, 0x0, 0x915a34c62d5ffeac, 0x1],
}
XCLASS = "ERREERE" + "E" * 8  # p2 cycles, p3 walks, p6 L1D recorded
WV = {
    "crevwin-w0": [0x0, 0x1, 0x1, 0x0, 0x0, 0x0, 0x0, 0x6, 0x186b000006ba48, 0x1, 0x1, 0x19, 0x19, 0x19, 0x19, 0x18, 0x18, 0x18, 0x0, 0x0, 0x7],
    "crevwin-w1": [0x0, 0x1, 0x1, 0x0, 0x0, 0x0, 0x0, 0x6, 0x186b000006ba48, 0x1, 0x1, 0x19, 0x19, 0x19, 0x19, 0x19, 0x18, 0x18, 0x0, 0x0, 0x7],
    "crevwin-w2": [0x0, 0x1, 0x1, 0x0, 0x0, 0x0, 0x0, 0x6, 0x186b000006ba48, 0x1, 0x1, 0x19, 0x19, 0x19, 0x19, 0x18, 0x19, 0x18, 0x0, 0x0, 0x7],
    "crevwin-w4": [0x0, 0x1, 0x1, 0x0, 0x0, 0x0, 0x19, 0x6, 0x186b000006ba48, 0x1, 0x1, 0x19, 0x19, 0x19, 0x19, 0x18, 0x18, 0x18, 0x0, 0x0, 0x8],
    "crevwin-w7": [0x0, 0x1, 0x1, 0x0, 0x0, 0x19, 0x19, 0x6, 0x186b000006ba48, 0x1, 0x1, 0x19, 0x19, 0x19, 0x19, 0x19, 0x18, 0x18, 0x0, 0x0, 0x9],
}
CK = {"crevcost-c1k": 0xb77fa93c5df4673f, "crevcost-s1k": 0x2dba475a39a09af7,
      "crevcost-c100k": 0xc88f880d32cb97b5, "crevcost-s100k": 0x1c53590c08cecfb6,
      "crevcost-c450k": 0xa3ad50b06e70469a, "crevcost-s450k": 0xdc01753bbfd369ea}
B42 = {("c", 100000): 70.4, ("s", 100000): 107.5, ("c", 450000): 71.0, ("s", 450000): 108.2}
EB0 = {("c", 100000): 40.8, ("s", 100000): 47.1, ("c", 450000): 41.2, ("s", 450000): 47.6}
EXPECT = ["sublet-life", "csmint-vm", "csmint-vm-nc", "csmint-pmp", "b5b2-ldcexc2", "sstc-board", "crevx1", "crevx2", "crevx3",
          "crevx4", "crevwin-w0", "crevwin-w1", "crevwin-w2", "crevwin-w4", "crevwin-w7", "crevcost-c1k", "crevcost-s1k",
          "crevcost-c100k", "crevcost-s100k", "crevcost-c100k-t", "crevcost-s100k-t", "crevcost-c450k", "crevcost-s450k",
          "crevcost-c450k-t", "crevcost-s450k-t"]   # PREREG.md's boot order
FOLD = {
    "csmint-vm": [0x0, 0x3, 0x6, 0xf, 0x80003000, 0x5a5a5a5a5a5a5a5a, 0xf, 0x80004000, 0x5a5a5a5a5a5a5a5a, 0xd, 0x40000000, 0xf,
                  0x40000000, 0xf, 0x80003000, 0x5a5a5a5a5a5a5a5a, 0xd, 0x80008100, 0x0, 0x4, 0x8, 0x77, 0x77, 0x77, 0x77,
                  0x8000000000010000, 0x5, 0x0, 0x3, 0x6],
    "csmint-vm-nc": [0x0, 0x3, 0x6, 0xf, 0x80003000, 0x5a5a5a5a5a5a5a5a, 0xf, 0x80004000, 0x5a5a5a5a5a5a5a5a, 0xd, 0x40000000, 0xf,
                     0x40000000, 0xf, 0x80003000, 0x5a5a5a5a5a5a5a5a, 0xd, 0x80008100, 0x0, 0x4, 0x8, 0xd, 0x800080008100, 0xf,
                     0x800080008140, 0x8000000000010000, 0x5, 0x0, 0x3, 0x8],
    "csmint-pmp": [0x0, 0x0, 0x5a5a5a5a5a5a5a5a, 0x7, 0x80002000, 0x5a5a5a5a5a5a5a5a, 0x7, 0x80002010, 0x5a5a5a5a5a5a5a5a, 0x0, 0x3,
                   0x77, 0x77, 0x77, 0x2, 0x2],
    "b5b2-ldcexc2": [0x18, 0x1],
}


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
    if len(sv) != n:
        return None
    return n, [int(x, 16) for x in sv]


def parse_cc(name):
    m = re.match(r"crevcost-([cs])(\d+)k(-t)?$", name)
    return (m.group(1), int(m.group(2)) * 1000, bool(m.group(3))) if m else None


def grade_x(name, v):
    e = XV[name]
    miss = [f"p{i + 1} {hex(v[i])} want {hex(e[i])}" for i, c in enumerate(XCLASS) if c == "E" and v[i] != e[i]]
    rep = f"cycles {v[1]} (sim {e[1]}) walks {v[2]} (sim {e[2]}) l1d {v[5]} (sim {e[5]})"
    return miss, False, rep


def grade_w(name, v):
    e = WV[name]
    if v[2] != 1:
        return [], True, f"p3 {hex(v[2])}: not one window, arm VOID"
    miss = []
    for p, want in ((1, 0x0), (8, 0x6), (9, 0x186b000006ba48), (10, 1), (11, 1), (12, 0x19), (13, 0x19), (14, 0x19),
                    (15, 0x19), (19, 0x0), (20, 0x0)):
        if v[p - 1] != want:
            miss.append(f"p{p} {hex(v[p - 1])} want {hex(want)}")
    if v[1] < 1:
        miss.append(f"p2 {hex(v[1])} want >= 1")
    for p in (16, 17, 18):
        if v[p - 1] not in (0x18, 0x19):
            miss.append(f"p{p} {hex(v[p - 1])} want 0x18 or 0x19")
    diff = [f"p{p} {hex(v[p - 1])} (sim {hex(e[p - 1])})" for p in (4, 5, 6, 7, 16, 17, 18, 21) if v[p - 1] != e[p - 1]]
    rep = "stop-dependent positions = sim" if not diff else "stop-dependent, differ from sim (a different stop, not a miss): " + ", ".join(diff)
    return miss, False, rep


def ids(lay):
    return [0x80000100, 0x80000200, 0x80000300] if lay == "s" else [0x80000007, 0x80000008, 0x80000009]


def grade_cc(name, v):
    lay, n, tim = parse_cc(name)
    nn = n + 1
    miss = []

    def want(pos, ok, what):
        if not ok:
            miss.append(f"p{pos} {hex(v[pos - 1])} {what}")
    want(1, v[0] == 0, "cause != 0")
    want(13, v[12] == 0x19, "dead-o != 0x19")
    want(15, v[14] == 1, "M traps != 1")
    for i, x in enumerate(ids(lay)):
        want(10 + i, v[9 + i] == x, f"id != {hex(x)}")
    if not tim:
        for p in (5, 7, 8, 9):
            want(p, v[p - 1] == 0, "!= 0 without the timer")
        want(4, 2.26 * nn <= v[3] <= 2.28 * nn, "accesses outside [2.26 n, 2.28 n]")
    else:
        want(4, 2.26 * nn <= v[3] <= 2.35 * nn, "accesses outside [2.26 n, 2.35 n]")
        want(5, 1 <= v[4] <= v[7], "replays not in [1, p8]")
    if lay == "c":
        want(3, v[2] <= 0.02 * nn, "contiguous walks > 0.02 n")
    else:
        want(3, 0.95 * nn <= v[2] <= 1.40 * nn, "scattered walks outside [0.95 n, 1.40 n]")
    if name in CK:
        want(14, v[13] == CK[name], f"checksum != {hex(CK[name])}")
    void = tim and v[7] == 0
    cost = (v[1] - (v[8] if tim else 0)) / nn
    rep = f"cycles {v[1]} per-node {cost:.1f} walks {v[2]} ({v[2] / nn:.3f}/n) acc {v[3]} ({v[3] / nn:.3f}/n) l1d {v[5]}"
    if (lay, n) in B42:
        rep += f" ms@25MHz {v[1] / 25000:.1f} | b42c8c644 {B42[(lay, n)]} -> {cost / B42[(lay, n)]:.3f}x | eb0eed044 {EB0[(lay, n)]} -> {cost / EB0[(lay, n)]:.3f}x"
    if tim:
        rep += f" replays {v[4]} traps {v[6]} at-site {v[7]} handler {v[8]}"
    return miss, void, rep, v[13]


def main():
    if len(sys.argv) not in (2, 3):
        print("usage: ccv-grade.py <session dir>"); sys.exit(1)
    d = sys.argv[1]
    ctl = json.load(open(CCKIT))["sublet-life"]
    alld = sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x)) and re.match(r"\d\d-", x))
    # The runner keeps a load that FAILED TO START (no UART byte, no SR line) as NN-<image>.failed-start-K and reruns it
    # once into NN-<image>. Such a directory is an infra attempt, not an image: noted, never graded (fixed 2026-12-14
    # after the first real session, where csmint-vm-nc's kept attempt was counted as a 26th image).
    dirs = [x for x in alld if ".failed-start-" not in x]
    fs = [x for x in alld if ".failed-start-" in x]
    lines, read_any, bad, fgate_bad, ctl_bad, sums = [], False, 0, 0, False, {}
    if False:
        r = read(sys.argv[2])
        if r is None or r[0] != 3:
            lines.append(f"VOID IMAGE pre-flash sstc-board on b42c8c644: {'no reading' if r is None else 'SR ' + str(r[0])}")
            bad += 1; fgate_bad += 1
        else:
            ok = r[1][0] == 0xbad and r[1][1] == 0x9
            lines.append(f"{'PASS ' if ok else 'MISS '} pre-flash sstc-board on b42c8c644 (functional gate): "
                         f"{hex(r[1][0])} {hex(r[1][1])}{'' if ok else ' want 0xbad 0x9: the Sstc test does not discriminate'}")
            bad += not ok; fgate_bad += not ok
    # Every image of PREREG.md's table must be present: a missing image is NO READING, never a smaller "ALL PASS".
    have = {x[3:] for x in dirs}
    for name in EXPECT:
        if name not in have:
            lines.append(f"NO READING {name} (absent from the session)"); bad += 1
            if name in XV or name in WV or name == "sstc-board":
                fgate_bad += 1
            if name == "sublet-life":
                ctl_bad = True
    for x in fs:
        lines.append(f"NOTE  {x}: a load that failed to start, rerun by the runner as {x.split('.failed-start-')[0]}; not an image")
    for x in dirs:
        name = x[3:]
        r = read(os.path.join(d, x, "uart.txt"))
        if r is None:
            lines.append(f"NO READING {name}"); bad += 1
            if name in XV or name in WV or name == "sstc-board":
                fgate_bad += 1
            if name == "sublet-life":
                ctl_bad = True
            continue
        read_any = True
        n, v = r
        if name == "sublet-life":
            if n != ctl["sr"]:
                lines.append(f"VOID IMAGE {name}: SR {n} want {ctl['sr']}"); bad += 1; ctl_bad = True; continue
            m = [(i + 1, hex(v[i]), ctl["vector"][i]) for i, c in enumerate(ctl["classes"]) if c == "E" and hex(v[i]) != ctl["vector"][i]]
            lines.append(f"{'EXACT' if not m else 'MISS '} {name} (control){'' if not m else ' ' + str(m)}")
            bad += bool(m); ctl_bad = ctl_bad or bool(m)
        elif name in FOLD:
            e = FOLD[name]
            if n != len(e):
                lines.append(f"VOID IMAGE {name}: SR {n} want {len(e)}"); bad += 1; continue
            m = [(i + 1, hex(v[i]), hex(e[i])) for i in range(n) if v[i] != e[i]]
            lines.append(f"{'EXACT' if not m else 'MISS '} {name} (fold-in){'' if not m else ' ' + str(m)}")
            bad += bool(m)
        elif name == "sstc-board":
            if n != 3:
                lines.append(f"VOID IMAGE {name}: SR {n} want 3"); bad += 1; fgate_bad += 1; continue
            m = []
            if v[0] != 0x600d:
                m.append(f"p1 {hex(v[0])} want 0x600d (check p2 = {v[1]} failed)")
            if v[1] != 0xd:
                m.append(f"p2 {hex(v[1])} want 0xd")
            if not 0 <= v[2] <= 63:
                m.append(f"p3 {v[2]} outside [0, 63]")
            lines.append(f"{'PASS ' if not m else 'MISS '} {name} (functional gate): time - mtime = {v[2]} (sim 2){'' if not m else ' MISSES ' + str(m)}")
            bad += bool(m); fgate_bad += bool(m)
        elif name in XV or name in WV:
            sr = 15 if name in XV else 21
            if n != sr:
                lines.append(f"VOID IMAGE {name}: SR {n} want {sr}"); bad += 1; fgate_bad += 1; continue
            m, void, rep = (grade_x if name in XV else grade_w)(name, v)
            tag = "VOID " if void else ("PASS " if not m else "MISS ")
            lines.append(f"{tag} {name} (functional gate): {rep}{'' if not m else ' MISSES ' + str(m)}")
            bad += bool(m) or void
            fgate_bad += bool(m)
        elif parse_cc(name):
            if n != 15:
                lines.append(f"VOID IMAGE {name}: SR {n} want 15"); bad += 1; continue
            m, void, rep, ck = grade_cc(name, v)
            sums[name] = ck
            tag = "VOID " if void else ("PASS " if not m else "MISS ")
            lines.append(f"{tag} {name}: {rep}{'' if not m else ' MISSES ' + str(m)}")
            bad += bool(m) or void
        else:
            lines.append(f"UNKNOWN IMAGE {name}"); bad += 1
    for a in sorted(sums):
        if a.endswith("-t") and a[:-2] in sums:
            eq = sums[a] == sums[a[:-2]]
            lines.append(f"{'PAIR ' if eq else 'MISS '} p14 {a} {'==' if eq else '!='} {a[:-2]} ({hex(sums[a])} / {hex(sums[a[:-2]])})")
            bad += not eq
    if not read_any:
        print("NO DATA: no image could be read in", d); sys.exit(1)
    if ctl_bad:
        print("BOOT VOID: the control (#1 sublet-life) did not read its vector; nothing in this boot is graded")
    elif fgate_bad:
        print(f"FUNCTIONAL GATES MISS ({fgate_bad}): every crevcost cost reading is VOID; report to the runtime lane first")
    else:
        print("FUNCTIONAL GATES: all read (window arms VOID by p3 are listed below and do not count as misses)")
    for l in lines:
        print(l)
    print(f"CCV-GRADE: {'ALL PASS' if not bad else str(bad) + ' failing'} over {len(dirs)} images")
    sys.exit(2 if bad else 0)


main()
