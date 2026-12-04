#!/usr/bin/env python3
"""grade-ik-probe.py <session dir> <seal> : grade one board run of ik-probe (PREREG.md beside this file) from
<session>/ik-probe/uart.txt or the bare runner's <session>/NN-ik-probe/uart.txt (exactly one match; SR/SV as CAP_PASS
prints them). <seal> is a key of seals.json,
which gives the seal's I$ line (16 or 64 bytes). Every expectation is read from the kit's JSON files, never from prose.
Image hashes and the resident bitstream are checked by the runner before the load, not here.
Per the PREREG:
- VOID: no capture, SR != 21, an SV count != SR, or REPS (the last value) != 8.
- MISS (FAIL-E): an instret sum off expected-vector.json (the image's instruction count is the same on every seal).
- MISS (line): C24's misses per rep outside the band for the seal's line (16 B: [1536, 1600]; 64 B: [384, 416]) -- the
  probe's check that the resident bitstream has the line width the seal claims.
- MISS (warm): W24's misses per rep above 4 (the 24 KiB block must stay resident).
- Readings, not graded here: P = cycles per refill, FE = fetch-empty cycles per refill, both from C24 - W24, and the
  40 KiB pair. k comes from two seals' P (k-pair below).
Exit 0 = AS PREDICTED, 1 = MISS, 2 = VOID / NO DATA / unreadable expectation. Written 2026-12-04.
k-pair: grade-ik-probe.py --k <session16> <seal16> <session64> <seal64> prints k = (P64 - P16) / 6 after grading both."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SECS = ["C24", "W24", "C40", "W40"]
FIELDS = ["cycles", "instret", "ev1", "ev16", "ev15"]
BANDS = {16: (1536, 1600), 64: (384, 416)}


def read(sess):
    # <session>/ik-probe/uart.txt, or the bare runner's <session>/NN-ik-probe/uart.txt (exactly one match, else no data)
    c = [q for q in [Path(sess) / "ik-probe" / "uart.txt"] + sorted(Path(sess).glob("[0-9][0-9]-ik-probe/uart.txt"))
         if q.is_file()]
    if len(c) != 1:
        return None
    p = c[0]
    t = p.read_text(errors="replace")
    return re.findall(r"SR ([0-9A-Fa-f]{16})", t), [int(v, 16) for v in re.findall(r"SV ([0-9A-Fa-f]{16})", t)]


def grade(sess, seal, quiet=False):
    say = (lambda *a: None) if quiet else print
    try:
        exp = json.load(open(HERE / "expected-vector.json"))
        seals = json.load(open(HERE / "seals.json"))
        want_instret = [int(x) for x in exp["instret_sums"]]
        reps = int(exp["reps"])
    except (OSError, KeyError, ValueError) as e:
        say(f"IKP expectations unreadable: {e}"); return 2, None
    seals = {k: v for k, v in seals.items() if not k.startswith("_")}
    if seal not in seals:
        say(f"IKP unknown seal {seal}; have {sorted(seals)}"); return 2, None
    line = int(seals[seal]["icache_line_bytes"])
    r = read(sess)
    if r is None:
        say(f"IKP {seal} NO DATA -> VOID"); return 2, None
    sr, sv = r
    if not (len(sr) == 1 and int(sr[0], 16) == 21 and len(sv) == 21):
        say(f"IKP {seal} VOID: SR {sr}, {len(sv)} values, want 21"); return 2, None
    if sv[20] != reps:
        say(f"IKP {seal} VOID: REPS {sv[20]} want {reps}"); return 2, None
    s = {k: dict(zip(FIELDS, sv[i * 5:(i + 1) * 5])) for i, k in enumerate(SECS)}
    say(f"IKP {seal} read: " + " ".join(f"{x:#x}" for x in sv))
    worst = 0
    bad = [f"{k}.instret {s[k]['instret']} want {w}" for k, w in zip(SECS, want_instret) if s[k]["instret"] != w]
    if bad:
        say(f"IKP {seal} MISS (FAIL-E): {'; '.join(bad)}"); worst = 1
    lo, hi = BANDS[line]
    c24 = s["C24"]["ev1"] / reps
    if not lo <= c24 <= hi:
        say(f"IKP {seal} MISS (line): C24 misses/rep {c24:.1f} outside [{lo}, {hi}] for a {line}-byte line"); worst = 1
    w24 = s["W24"]["ev1"] / reps
    if w24 > 4:
        say(f"IKP {seal} MISS (warm): W24 misses/rep {w24:.1f} > 4"); worst = 1
    dm = s["C24"]["ev1"] - s["W24"]["ev1"]
    P = (s["C24"]["cycles"] - s["W24"]["cycles"]) / dm if dm > 0 else float("nan")
    FE = (s["C24"]["ev15"] - s["W24"]["ev15"]) / dm if dm > 0 else float("nan")
    say(f"IKP {seal} readings ({line}-byte line): P {P:.2f} cycles/refill; FE {FE:.2f} fetch-empty/refill; "
        f"C24 misses/rep {c24:.1f}; W24 misses/rep {w24:.2f}; C40/W40 misses/rep {s['C40']['ev1'] / reps:.1f} / "
        f"{s['W40']['ev1'] / reps:.1f}; cycles/rep C24 {s['C24']['cycles'] / reps:.0f} W24 {s['W24']['cycles'] / reps:.0f} "
        f"C40 {s['C40']['cycles'] / reps:.0f} W40 {s['W40']['cycles'] / reps:.0f}")
    say(f"IKP {seal} {['AS PREDICTED', 'MISS', 'VOID'][worst]}")
    return worst, (P, line)


def main():
    a = sys.argv[1:]
    if len(a) == 2:
        sys.exit(grade(*a)[0])
    if len(a) == 5 and a[0] == "--k":
        r1, v1 = grade(a[1], a[2]); r2, v2 = grade(a[3], a[4])
        if max(r1, r2) == 2 or v1 is None or v2 is None:
            print("IKP k: VOID (a side is void)"); sys.exit(2)
        if not (v1[1] == 16 and v2[1] == 64):
            print("IKP k: VOID (need a 16-byte seal then a 64-byte seal)"); sys.exit(2)
        print(f"IKP k = (P64 {v2[0]:.2f} - P16 {v1[0]:.2f}) / 6 = {(v2[0] - v1[0]) / 6:.2f} cycles per extra beat")
        sys.exit(max(r1, r2))
    print(__doc__); sys.exit(2)


if __name__ == "__main__":
    main()
