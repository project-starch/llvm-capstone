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
    # the full list (--all) and its per-image rules, each fired both ways
    A = ["--all"]
    for tree in ("8b8bb0ae8", "282cbfa6b"):
        v = vec(tree)
        res.append(case(f"{tree} --all exact", tree, v, 0, imgs=A))
        res.append(case(f"{tree} named subset in board order", tree, v, 0, imgs=["sublet-life", "sstc-board", "ik-probe"]))
        w = json.loads(json.dumps(v)); w["sstc-board"][2] = 0x3f
        res.append(case(f"{tree} sstc p3 0x3f (range edge) -> PASS", tree, w, 0, imgs=A))
        w = json.loads(json.dumps(v)); w["sstc-board"][2] = 0x40
        res.append(case(f"{tree} sstc p3 0x40 -> FAIL", tree, w, 1, imgs=A))
        w = json.loads(json.dumps(v)); w["sstc-board"][0] = 0xbad
        res.append(case(f"{tree} sstc p1 0xbad -> FAIL", tree, w, 1, imgs=A))
        w = json.loads(json.dumps(v)); w["ik-probe"][0] += 12345; w["ik-probe"][19] += 7
        res.append(case(f"{tree} ik cycles/events (R) moved -> PASS", tree, w, 0, imgs=A))
        w = json.loads(json.dumps(v)); w["ik-probe"][1] += 1
        res.append(case(f"{tree} ik C24 instret off -> FAIL", tree, w, 1, imgs=A))
        w = json.loads(json.dumps(v)); w["ik-probe"][2] = 416 * 8
        res.append(case(f"{tree} ik C24 misses 416/rep (band edge) -> PASS", tree, w, 0, imgs=A))
        w = json.loads(json.dumps(v)); w["ik-probe"][2] = 1538 * 8
        res.append(case(f"{tree} ik C24 misses at a 16-byte line -> FAIL", tree, w, 1, imgs=A))
        w = json.loads(json.dumps(v)); w["ik-probe"][7] = 0x21
        res.append(case(f"{tree} ik W24 misses 0x21 -> FAIL", tree, w, 1, imgs=A))
        w = json.loads(json.dumps(v)); w["crvc-smode"][4] = 0x0
        res.append(case(f"{tree} crvc-smode p5 0 (eb0eed044's, no CRVC) -> FAIL", tree, w, 1, imgs=A))
        w = json.loads(json.dumps(v)); w["crvc"] = [0xd7, 0x32, 0x2, 0x0, 0x0]
        res.append(case(f"{tree} crvc = eb0eed044's vector -> FAIL", tree, w, 1, imgs=A))
        w = json.loads(json.dumps(v)); w["crvc"][0] ^= 1
        res.append(case(f"{tree} crvc off, minimum set graded by default -> PASS", tree, w, 0))
    v = vec("8b8bb0ae8"); T = "8b8bb0ae8"
    w = json.loads(json.dumps(v)); w["crevx1"][1] += 99; w["crevx3"][2] = 0x5; w["crevx4"][5] = 0x7
    res.append(case("crevx R positions (cycles, walks, L1D) moved -> PASS", T, w, 0, imgs=A))
    w = json.loads(json.dumps(v)); w["crevx2"][3] += 1
    res.append(case("crevx2 p4 record accesses (E) off -> FAIL", T, w, 1, imgs=A))
    w = json.loads(json.dumps(v)); w["crevx4"][13] ^= 1
    res.append(case("crevx4 checksum off -> FAIL", T, w, 1, imgs=A))
    w = json.loads(json.dumps(v)); w["crevwin-w7"][4:7] = [0x0, 0x0, 0x0]; w["crevwin-w7"][15] = 0x18; w["crevwin-w7"][20] = 0x7
    res.append(case("crevwin-w7 at another stop (R and 0x18/0x19 moved) -> PASS", T, w, 0, imgs=A))
    w = json.loads(json.dumps(v)); w["crevwin-w1"][15] = 0x0
    res.append(case("crevwin-w1 p16 live (0x0) -> FAIL", T, w, 1, imgs=A))
    w = json.loads(json.dumps(v)); w["crevwin-w1"][1] = 0x0
    res.append(case("crevwin-w1 p2 below its minimum -> FAIL", T, w, 1, imgs=A))
    w = json.loads(json.dumps(v)); w["crevwin-w1"][11] = 0x0
    res.append(case("crevwin-w1 p12 o live (E) -> FAIL", T, w, 1, imgs=A))
    w = json.loads(json.dumps(v)); w["crevwin-w2"][2] = 0x2
    res.append(case("crevwin-w2 two windows -> ARM VOID", T, w, 2, imgs=A))
    w = json.loads(json.dumps(v)); w["crevwin-w2"][2] = 0x2; w["crevx1"][0] = 0x0
    res.append(case("crevwin-w2 ARM VOID + crevx1 FAIL -> FAIL (outranks)", T, w, 1, imgs=A))
    w = json.loads(json.dumps(v)); del w["crevx3"]
    res.append(case("crevx3 missing under --all -> VOID", T, w, 2, imgs=A))
    res.append(case("crevx1 asked of nb-spatial (no entry) -> 2", "282cbfa6b", vec("282cbfa6b"), 2,
                    imgs=["sublet-life", "crevx1"]))
    print("SELFTEST PASS" if all(res) else f"SELFTEST FAIL ({res.count(False)} cases)")
    sys.exit(0 if all(res) else 1)


if __name__ == "__main__":
    main()
