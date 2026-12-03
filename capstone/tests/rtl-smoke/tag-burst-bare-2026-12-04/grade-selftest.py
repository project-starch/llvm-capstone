#!/usr/bin/env python3
"""grade-selftest.py: the grader's positive and negative controls, on board-format captures built from the image sims
(expected-vectors-b42c8c644.json and control-columns.json; the UART form is CAP_PASS's: "SR <16 hex>", then one
"SV <16 hex>" per value, CRLF). Each case states the exit code grade-tag-burst.py must return. Exit 0 = every case as
stated, 1 = any case not. Written 2026-12-03."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = json.load(open(HERE / "expected-vectors-b42c8c644.json"))["images"]
CTL = json.load(open(HERE / "control-columns.json"))["columns"]


def capture(vec, splice=None):
    lines = ["SUPTEST BEGIN X", "SB1", f"SR {len(vec):016X}"] + [f"SV {v:016X}" for v in vec] + ["SUPTEST END"]
    t = "\r\n".join(lines) + "\r\n"
    if splice:
        i = t.index("SV ", t.index("SV ") + 1) + 7          # inside the second SV token
        t = t[:i] + splice + t[i:]
    return t


def session(root, ctl_col="b42c8c644", edit=None, drop=None, splice=None):
    vecs = {"sublet-life": [int(x, 16) for x in CTL[ctl_col]["vector"]]}
    for img in [k for k in EXP if k != "sublet-life"]:
        vecs[img] = [int(x, 16) for x in EXP[img]["vector"]]
    if edit:
        edit(vecs)
    for img, v in vecs.items():
        if img == drop:
            continue
        d = Path(root) / img
        d.mkdir(parents=True)
        (d / "uart.txt").write_text(capture(v, splice if img == "tag-burst-21-1" else None))


def bump(img, idx, by):
    def f(v):
        v[img][idx] += by
    return f


def setx(img, x):
    def f(v):
        v[img][8] = v[img][0] + int(x * 2048)
    return f


def both(*fs):
    def f(v):
        for g in fs:
            g(v)
    return f


CLASS_CASES = [
    ("silicon-like: every arm hidden", both(setx("tag-expose-2", 0), setx("tag-burst-21-1", 0), setx("tag-burst-21-5", 0)),
     ["hidden even when saturated", "tag-burst-21-1: HIDDEN", "tag-burst-21-5: HIDDEN"]),
    ("reference 15, bursts 10 and 3", both(setx("tag-expose-2", 15), setx("tag-burst-21-1", 10), setx("tag-burst-21-5", 3)),
     ["tag writes exposed when saturated", "tag-burst-21-1: EXPOSED", "tag-burst-21-5: PARTIAL"]),
    ("the image sims as they are (simulator saturated)", None,
     ["tag-burst-21-1: EXPOSED", "tag-burst-21-5: EXPOSED"]),
]

CASES = [
    ("exact sim vectors, b42c8c644 column", {}, "b42c8c644", 0),
    ("exact sim vectors, graded on 8cce17865 (the same control column)", {}, "8cce17865", 0),
    ("WRONG COLUMN: b42c8c644 control graded as 56a2b305f", {}, "56a2b305f", 2),
    ("+Spatial control on its own column", {"ctl_col": "56a2b305f"}, "56a2b305f", 0),
    ("control differing only at class U, 0-based 26..33 (the board's seven captures' shape)",
     {"edit": lambda v: [v["sublet-life"].__setitem__(i, v["sublet-life"][i] ^ 0x55) for i in range(26, 34)]}, "b42c8c644", 0),
    ("control differing only at class U, 0-based 27, 29, 31, 33 (the eighth capture's shape)",
     {"edit": lambda v: [v["sublet-life"].__setitem__(i, v["sublet-life"][i] + 1) for i in (27, 29, 31, 33)]}, "b42c8c644", 0),
    ("+Spatial control with residue in all pool slots (gbS's board-2 shape)",
     {"ctl_col": "56a2b305f", "edit": lambda v: [v["sublet-life"].__setitem__(i, 0xffffffffffffffff if i % 2 == 0 else 0)
                                                  for i in range(14, 34)]}, "56a2b305f", 0),
    ("the same residue on a Full-column control (slot 0 is class E there)",
     {"edit": lambda v: [v["sublet-life"].__setitem__(i, 0xffffffffffffffff if i % 2 == 0 else 0) for i in range(14, 34)]},
     "b42c8c644", 2),
    ("control off at class-E index 23 (pool slot 4, just below the U range)", {"edit": bump("sublet-life", 23, 1)}, "b42c8c644", 2),
    ("control off at its trap count (index 34, just above the U range)", {"edit": bump("sublet-life", 34, 1)}, "b42c8c644", 2),
    ("control off at a cause (index 3)", {"edit": bump("sublet-life", 3, 1)}, "b42c8c644", 2),
    ("one PERTURBED class-E value: tag-burst-21-1 B.instret + 1", {"edit": bump("tag-burst-21-1", 9, 1)}, "b42c8c644", 1),
    ("perturbed class-E: tag-expose-2 M.ev6 - 1", {"edit": bump("tag-expose-2", 29, -1)}, "b42c8c644", 1),
    ("prediction missed: tag-burst-21-1 F cycles + 2 %", {"edit": bump("tag-burst-21-1", 16, 2000)}, "b42c8c644", 1),
    ("class-P deviation only: F.ev26 + 3 (printed, not graded)", {"edit": bump("tag-burst-21-1", 19, 3)}, "b42c8c644", 0),
    ("VOID: U.ev26 = 5 (a page left marked)", {"edit": bump("tag-burst-21-1", 3, 5)}, "b42c8c644", 2),
    ("VOID: an ev27 fill in F", {"edit": bump("tag-expose-2", 23, 1)}, "b42c8c644", 2),
    ("VOID: last SV lost (32 values)", {"edit": lambda v: v["tag-expose-2"].pop()}, "b42c8c644", 2),
    ("VOID: a console splice inside an SV token", {"splice": "\r\n[  12.345] spliced\r\n"}, "b42c8c644", 2),
    ("NO DATA: tag-expose-2 missing", {"drop": "tag-expose-2"}, "b42c8c644", 2),
    ("NO DATA: control missing", {"drop": "sublet-life"}, "b42c8c644", 2),
]


def main():
    bad = 0
    for name, kw, col, want in CASES:
        with tempfile.TemporaryDirectory() as root:
            session(root, **kw)
            r = subprocess.run([sys.executable, str(HERE / "grade-tag-burst.py"), root, col], capture_output=True, text=True)
        last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
        ok = r.returncode == want
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} exit {r.returncode} (want {want}) {name} :: {last}")
    for name, edit, need in CLASS_CASES:
        with tempfile.TemporaryDirectory() as root:
            session(root, edit=edit) if edit else session(root)
            r = subprocess.run([sys.executable, str(HERE / "grade-tag-burst.py"), root, "b42c8c644"], capture_output=True,
                               text=True)
        miss = [n for n in need if n not in r.stdout]
        ok = r.returncode == 0 and not miss
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} exit {r.returncode} (want 0) classify: {name} :: {'all lines present' if not miss else 'missing ' + str(miss)}")
    print("SELFTEST", "PASS" if not bad else f"FAIL ({bad})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
