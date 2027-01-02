#!/usr/bin/env python3
"""lat-grade.py -- grade a lat-chase session and derive its readings (rtl lane, 2027-01-02).

  lat-grade.py <expected-vectors.json> [--full <result-lines>] [--plain <result-lines>]

Reads the `NN-<image> SR n SV ...` lines of each arm's session. Per image: SR and every E position exactly against this
kit's expected vector for that arm (PREREG rules 1-3); the trigger, L1D misses at 4 KiB and 4 MiB (rule 4). Per arm, from lat-plain: cycles per dependent load L(S) at each
size, the median of the three passes / 16384, and D = L(4 MiB) - L(4 KiB). With both arms: D_F - D_P against the
pre-registered band and F/P = D_F / D_P (rule 5). Full: the tag-read readings from lat-marked (rule 6).
Exit 0 when every graded check holds, 1 on any VOID or failed check, 2 when an expected row is missing (no data is an
error, never a zero).
"""
import json, statistics, sys

SIZES = ["4 KiB", "16 KiB", "32 KiB", "64 KiB", "128 KiB", "256 KiB", "1 MiB", "4 MiB"]
LOADS = 16384

def rows_of(path):
    rows = {}
    for l in open(path):
        p = l.split()
        if len(p) > 3 and p[1] == "SR" and p[0][:2].isdigit():
            rows[p[0][3:]] = [int(x, 16) for x in p[4:]]
    return rows

def check(name, e, got):
    vec = [int(x, 16) for x in e["vector"]]; cls = e["classes"]
    if got is None:
        print(f"  {name}: NO ROW"); sys.exit(2)
    bad = [i + 1 for i, (c, a, b) in enumerate(zip(cls, vec, got)) if c == "E" and a != b]
    ok = len(got) == len(vec) and not bad
    print(f"  {name}: SR {len(got)} (expected {len(vec)}), E positions {cls.count('E')}, E mismatches {bad[:12]}"
          f"{' ...' if len(bad) > 12 else ''} -> {'OK' if ok else 'VOID'}")
    return ok

def passes(v, phase=0):
    """the 8 sizes x 3 passes x (cycles, instret, ev2, ev24, ev25) of one phase"""
    b = phase * 120
    return [[v[b + (s * 3 + k) * 5: b + (s * 3 + k) * 5 + 5] for k in range(3)] for s in range(8)]

def lat(v, phase=0):
    P = passes(v, phase)
    L = [statistics.median(p[0] for p in P[s]) / LOADS for s in range(8)]
    spread = [(max(p[0] for p in P[s]) - min(p[0] for p in P[s])) / LOADS for s in range(8)]
    return L, spread, P

def main():
    ev = json.load(open(sys.argv[1])); a = sys.argv[2:]
    arms = {a[i][2:]: a[i + 1] for i in range(0, len(a), 2)}
    ok = True; D = {}; sp = {}; guard_ok = False
    for arm, path in arms.items():
        exp = ev[arm]; rows = rows_of(path)
        print(f"== {arm} ({exp['seal']}), {path}")
        res = {n: check(n, e, rows.get(n)) for n, e in exp["images"].items()}
        ok &= all(res.values())
        if arm == "full" and not res.get("sublet-life", False):
            print("  RULE 1: the control missed -> the whole Full session is VOID"); ok = False; continue
        if arm == "plain" and res.get("lat-guardctl", False): guard_ok = True
        if arm == "plain" and not res.get("lat-guardctl", False):
            print("  RULE 3: lat-guardctl did not read guard 24 -> the guard is unproven on silicon; Plain's readings are not read")
            ok = False; continue
        if not res.get("lat-plain", False): continue
        L, s, P = lat(rows["lat-plain"])
        m4k = statistics.median(p[2] for p in P[0]); m4m = statistics.median(p[2] for p in P[7])
        trig = m4m >= 0.9 * LOADS and m4k <= 16
        print(f"  RULE 4 (the trigger): L1D misses per pass, median, 4 KiB {m4k} (<= 16), 4 MiB {m4m} (>= {0.9 * LOADS:.0f})"
              f" -> {'OK' if trig else 'VOID: the sizes did not hit / miss as designed; the reading is not read'}")
        if not trig: ok = False; continue
        for k in range(8): print(f"  lat-plain {SIZES[k]:>7}: {L[k]:7.3f} cycles/load (pass spread {s[k]:.3f})")
        D[arm] = L[7] - L[0]; sp[arm] = s[7]
        print(f"  D_{arm} = L(4 MiB) - L(4 KiB) = {D[arm]:.3f} cycles per load")
        if arm == "full" and res.get("lat-marked", False):
            for ph, what in ((0, "TWC on"), (1, "TWC off")):
                Lm, sm, Pm = lat(rows["lat-marked"], ph)
                ev24 = statistics.median(p[3] for p in Pm[7]); t = Lm[7] - L[7]
                print(f"  lat-marked phase {ph} ({what}) 4 MiB: {Lm[7]:.3f} cycles/load, ev24 per pass {ev24}, "
                      f"minus lat-plain: {t:.3f} cycles/load" + (f", {t * LOADS / ev24:.1f} cycles per tag read" if ev24 else ""))
    if "full" in D and not guard_ok:
        print("  RULE 3: Plain's lat-guardctl has not passed in this grading -> Full's D is recorded as 'guard unproven'")
    if "full" in D and "plain" in D:
        band = max(1.0, 2 * max(sp["full"], sp["plain"]))
        d = D["full"] - D["plain"]
        verdict = ("EQUAL: the extra Full cost is only MORE misses" if abs(d) <= band else
                   f"FULL HIGHER by {d:.3f} cycles per miss: each miss also costs more" if d > 0 else
                   f"FULL LOWER by {-d:.3f} cycles per miss (not expected; reported, not explained)")
        print(f"== RULE 5: D_F - D_P = {d:.3f} (band {band:.3f}); F/P = {D['full'] / D['plain']:.3f} -> {verdict}")
    sys.exit(0 if ok else 1)

main()
