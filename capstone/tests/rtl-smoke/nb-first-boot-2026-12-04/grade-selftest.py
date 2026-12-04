#!/usr/bin/env python3
"""grade-selftest.py: drive grade-nb-kit.py through every branch with synthetic captures built from the expected
vectors, and require each branch's exit status. Prints SELFTEST PASS (exit 0) or the failing cases (exit 1)."""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("g", HERE / "grade-nb-kit.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


def vec(tree):
    return {k: [int(x, 16) for x in v["vector"]] for k, v in g.load(tree).items()}


def session(root, vals, sr=None, numbered=False):
    for i, (img, v) in enumerate(vals.items()):
        d = Path(root) / (f"{i + 1:02d}-{img}" if numbered else img)
        d.mkdir(parents=True)
        n = len(v) if sr is None or img not in sr else sr[img]
        body = "noise SHA5\n" + f"SR {n:016x}\n" + "".join(f"SV {x:016x}\n" for x in v) + "PASS\n"
        (d / "uart.txt").write_text(body)


def case(name, tree, vals, want, sr=None, imgs=None, numbered=False):
    with tempfile.TemporaryDirectory() as t:
        session(t, vals, sr, numbered)
        got = g.grade(t, tree, imgs, quiet=True)
    ok = got == want
    print(f"{'ok  ' if ok else 'BAD '} {name}: exit {got}, want {want}")
    return ok


def main():
    res = []
    for tree in ("8b8bb0ae8", "282cbfa6b"):
        v = vec(tree)
        res.append(case(f"{tree} exact", tree, v, 0))
        res.append(case(f"{tree} exact, NN-<image> layout", tree, v, 0, numbered=True))
        w = json.loads(json.dumps(v)); w["b5b2-f1hazard"][0] ^= 1
        res.append(case(f"{tree} f1hazard pos 1 off -> FAIL", tree, w, 1))
        w = json.loads(json.dumps(v)); w["b5b2-auipcgp-smoke"][-1] += 1
        res.append(case(f"{tree} auipcgp last pos off -> FAIL", tree, w, 1))
        w = json.loads(json.dumps(v)); w["sublet-life"][33] = 0xffffffffffffffff
        res.append(case(f"{tree} control class-U pos 34 off -> PASS", tree, w, 0))
        w = json.loads(json.dumps(v)); w["sublet-life"][34] += 1
        res.append(case(f"{tree} control pos 35 (E) off -> VOID", tree, w, 2))
        w = json.loads(json.dumps(v)); del w["b5b2-f2ldc"]
        res.append(case(f"{tree} f2ldc missing -> VOID", tree, w, 2))
        res.append(case(f"{tree} f2ldc SR off -> VOID", tree, v, 2, sr={"b5b2-f2ldc": 8}))
        res.append(case(f"{tree} control not first -> 2", tree, v, 2, imgs=["b5b2-f2ldc", "sublet-life"]))
    # the other tree's bitstream resident: its control column graded against this tree's expectations
    res.append(case("nb-spatial capture graded as nb-full -> VOID", "8b8bb0ae8", vec("282cbfa6b"), 2))
    res.append(case("nb-full capture graded as nb-spatial -> VOID", "282cbfa6b", vec("8b8bb0ae8"), 2))
    # +Spatial's silicon class U as gbS read it (0xffff... / 0x0 alternating over positions 15-34) still grades PASS
    w = vec("282cbfa6b")
    for p in range(15, 35):
        w["sublet-life"][p - 1] = 0xffffffffffffffff if p % 2 else 0
    res.append(case("nb-spatial with gbS-style pool quadwords -> PASS", "282cbfa6b", w, 0))
    # ... and the same quadwords on nb-full fall inside E positions 15-24 -> VOID
    w = vec("8b8bb0ae8")
    for p in range(15, 35):
        w["sublet-life"][p - 1] = 0xffffffffffffffff if p % 2 else 0
    res.append(case("nb-full with gbS-style pool quadwords -> VOID", "8b8bb0ae8", w, 2))
    print("SELFTEST PASS" if all(res) else f"SELFTEST FAIL ({res.count(False)} cases)")
    sys.exit(0 if all(res) else 1)


if __name__ == "__main__":
    main()
