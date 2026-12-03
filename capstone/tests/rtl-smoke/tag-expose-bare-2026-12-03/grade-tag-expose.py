#!/usr/bin/env python3
"""grade-tag-expose.py <session dir> <seal column>: grade the tag-expose bare kit (PREREG.md beside this file) from the board's
recorder lines, <session>/<image>/uart.txt for image in sublet-life, tag-expose-21, tag-expose-64 (the board runners'
layout; the SR/SV reader is rfix-grade.py's). <seal column> names the bitstream the boots ran on: b42c8c644, 8cce17865 or
56a2b305f; it selects the control's expected vector from control-columns.json.
Every expectation is read from the kit's JSON files, never from prose. The image hashes and the resident bitstream are
checked by the runner before each boot, not here.
Per the PREREG:
- VOID: the control off its column at any class-E position (control-columns.json's class_u_indices_0based_by_column -- pool slots
  5-9 on the full unit, all ten on +Spatial -- are class U and not compared, as in the gap-batch kit); SR != 33 or the SV count != SR; U's ev24/ev26 != 0 or any ev27 != 0 (a page left
  marked or a fill: not a cold boot).
- MISS: any class-E position off its expected value (FAIL-E), or a prediction missed (GAP 64 X >= 1 cycle per write;
  F more than 1 % from U at either GAP).
- Class-P deviations (F's ev26 13, F's ev24 0, M's ev24 256 and ev26 1,164) are printed, not graded.
- The readings: drain, X, q, rho per GAP, and GAP 21's regime.
Exit 0 = AS PREDICTED, 1 = MISS, 2 = VOID or NO DATA or an unreadable expectation. Written 2026-12-03."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SECS = "UBFM"
FIELDS = ["cycles", "instret", "ev24", "ev26", "ev28", "ev6", "ev14", "ev27"]
# class E: (section, field) whose expected value must match exactly, plus the trap count
CLASS_E = [(s, f) for s in SECS for f in ("instret", "ev6", "ev27")] + [("U", "ev24"), ("U", "ev26"), ("B", "ev24"),
                                                                       ("B", "ev26")]
CLASS_P = [("F", "ev26"), ("F", "ev24"), ("M", "ev24"), ("M", "ev26")]


def read(sess, img):
    p = Path(sess) / img / "uart.txt"
    if not p.is_file():
        return None
    t = p.read_text(errors="replace")
    return re.findall(r"SR ([0-9A-Fa-f]{16})", t), [int(v, 16) for v in re.findall(r"SV ([0-9A-Fa-f]{16})", t)]


def split(vec):
    return {s: dict(zip(FIELDS, vec[i * 8:(i + 1) * 8])) for i, s in enumerate(SECS)}, vec[32]


def main():
    if len(sys.argv) != 3:
        print(__doc__); sys.exit(2)
    sess, col = sys.argv[1], sys.argv[2]
    try:
        exp = json.load(open(HERE / "expected-vectors-b42c8c644.json"))["images"]
        cj = json.load(open(HERE / "control-columns.json"))
        ctl, cub = cj["columns"], cj["class_u_indices_0based_by_column"]
    except (OSError, KeyError, ValueError) as e:
        print(f"TAGX expectations unreadable: {e}"); sys.exit(2)
    if col not in ctl:
        print(f"TAGX unknown seal column {col}; have {sorted(ctl)}"); sys.exit(2)
    if col not in cub:
        print(f"TAGX no class-U list for column {col}"); sys.exit(2)
    cu = set(cub[col])
    worst = 0

    want = [int(x, 16) for x in ctl[col]["vector"]]
    r = read(sess, "sublet-life")
    if r is None:
        print("TAGX sublet-life NO DATA -> VOID"); sys.exit(2)
    sr, sv = r
    d = [f"{i}: {a:#x}/{b:#x}" for i, (a, b) in enumerate(zip(sv, want)) if a != b and i not in cu]
    if not (len(sr) == 1 and int(sr[0], 16) == len(want) and len(sv) == len(want)) or d:
        print(f"TAGX VOID: the control sublet-life is not its {col} column (SR {sr}, {len(sv)} values, want {len(want)}; "
              f"read/want {'; '.join(d) or 'length only'})")
        sys.exit(2)
    u = [i for i, (a, b) in enumerate(zip(sv, want)) if a != b and i in cu]
    print(f"TAGX control sublet-life AS PREDICTED on the {col} column (class U differing at 0-based {u or 'none'})")

    got = {}
    for img in ("tag-expose-21", "tag-expose-64"):
        e = [int(x, 16) for x in exp[img]["vector"]]
        r = read(sess, img)
        if r is None:
            print(f"TAGX {img} NO DATA -> VOID"); worst = 2; continue
        sr, sv = r
        if not (len(sr) == 1 and int(sr[0], 16) == 33 and len(sv) == 33 and len(e) == 33):
            print(f"TAGX {img} VOID: SR {sr}, {len(sv)} values, want 33"); worst = 2; continue
        s, traps = split(sv)
        es, etraps = split(e)
        print(f"TAGX {img} read: {' '.join(f'{x:#x}' for x in sv)}")
        if s["U"]["ev24"] or s["U"]["ev26"] or any(s[k]["ev27"] for k in SECS):
            print(f"TAGX {img} VOID: U ev24 {s['U']['ev24']} ev26 {s['U']['ev26']}, ev27 {[s[k]['ev27'] for k in SECS]}"
                  " (pages left marked or a fill: not a cold boot)")
            worst = 2; continue
        bad = [f"{k}.{f} {s[k][f]:#x} want {es[k][f]:#x}" for k, f in CLASS_E if s[k][f] != es[k][f]]
        if traps != etraps:
            bad.append(f"traps {traps:#x} want {etraps:#x}")
        if bad:
            print(f"TAGX {img} MISS (FAIL-E): {'; '.join(bad)}"); worst = max(worst, 1)
        dev = [f"{k}.{f} {s[k][f]} (sim {es[k][f]})" for k, f in CLASS_P if s[k][f] != es[k][f]]
        print(f"TAGX {img} class P: {'as simulated' if not dev else 'DEVIATES: ' + '; '.join(dev)}")
        got[img] = s

    for img, s in got.items():
        U, B, F = s["U"]["cycles"], s["B"]["cycles"], s["F"]["cycles"]
        w = s["B"]["ev26"]
        X = (B - U) / w if w else float("nan")
        q = s["B"]["ev28"] / w - 1 if w else float("nan")
        den = s["B"]["ev28"] - w
        rho = (B - U) / den if den > 0 else float("nan")
        fu = (F - U) / U
        print(f"TAGX {img} readings: drain {U / 2048:.2f} cycles/store; X {X:.2f} cycles/write; q {q:.2f}; rho {rho:.2f}; "
              f"F-U {fu * 100:+.2f} %; ev14 U/B/F/M {[s[k]['ev14'] for k in SECS]}")
        if abs(fu) > 0.01:
            print(f"TAGX {img} MISS: F is {fu * 100:+.2f} % from U (predicted within 1 %)"); worst = max(worst, 1)
        if img == "tag-expose-64" and not X < 1:
            print(f"TAGX {img} MISS: X {X:.2f} >= 1 at GAP 64 (predicted < 1)"); worst = max(worst, 1)

    if "tag-expose-21" in got and "tag-expose-64" in got:
        d21 = got["tag-expose-21"]["U"]["cycles"] / 2048
        d64 = got["tag-expose-64"]["U"]["cycles"] / 2048
        if d21 >= 0.6 * d64:
            regime = "SATURATED"
        elif abs(d21 - d64 * 21 / 64) <= 0.25 * d64 * 21 / 64:
            regime = "COMPUTE-BOUND"
        else:
            regime = "IN BETWEEN"
        print(f"TAGX GAP 21 regime: {regime} (drain21 {d21:.2f}, drain64 {d64:.2f}, compute-bound would be {d64 * 21 / 64:.2f})")

    print({0: "TAGX AS PREDICTED", 1: "TAGX MISS", 2: "TAGX VOID"}[worst])
    sys.exit(worst)


if __name__ == "__main__":
    main()
