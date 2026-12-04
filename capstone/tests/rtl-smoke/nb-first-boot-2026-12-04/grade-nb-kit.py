#!/usr/bin/env python3
"""grade-nb-kit.py <session dir> <tree> [image ...] : grade one first-boot session of nb-first-boot-2026-12-04
(PREREG.md beside this file) from <session>/<image>/uart.txt or <session>/NN-<image>/uart.txt (the bare runner's
layout), with SR/SV printed by CAP_PASS.
<tree> names expected-vectors-<tree>.json: 8b8bb0ae8 (nb-full) or 282cbfa6b (nb-spatial). The images default to every
image in that file, in the file's order. Image hashes and the resident bitstream are checked by the runner before the
load, not here. Every expectation is read from the JSON files, never from prose.
- VOID: the control (sublet-life, first) has no capture, an SR / SV count off, or any class-E position off; or the control
  equals the OTHER tree's column (the wrong bitstream is resident).
- An image after the control: no capture or an SR / SV count off -> NO DATA for that image (the session is VOID from
  there on: the ordering rule reads a run no further than its first failure); any class-E position off -> FAIL.
- Class U positions are printed and never graded.
Exit 0 = PASS, 1 = FAIL, 2 = VOID / NO DATA / unreadable expectation. Written 2026-12-04."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREES = {"8b8bb0ae8": "282cbfa6b", "282cbfa6b": "8b8bb0ae8"}
CONTROL = "sublet-life"


def load(tree):
    d = json.load(open(HERE / f"expected-vectors-{tree}.json"))
    return {k: v for k, v in d.items() if not k.startswith("_")}


def read(sess, img):
    # <session>/<image>/uart.txt, or the bare runner's <session>/NN-<image>/uart.txt (exactly one match, else no data)
    c = [p for p in [Path(sess) / img / "uart.txt"] + sorted(Path(sess).glob(f"[0-9][0-9]-{img}/uart.txt")) if p.is_file()]
    if len(c) != 1:
        return None
    p = c[0]
    t = p.read_text(errors="replace")
    return re.findall(r"SR ([0-9A-Fa-f]{16})", t), [int(v, 16) for v in re.findall(r"SV ([0-9A-Fa-f]{16})", t)]


def offs(got, e):
    u = set(e.get("class_u_positions_1based", []))
    return [(i + 1, f"{g:#x}", w) for i, (g, w) in enumerate(zip(got, e["vector"]))
            if i + 1 not in u and g != int(w, 16)]


def grade(sess, tree, imgs=None, quiet=False):
    say = (lambda *a: None) if quiet else print
    if tree not in TREES:
        say(f"NBK unknown tree {tree}; have {sorted(TREES)}"); return 2
    try:
        exp, other = load(tree), load(TREES[tree])
    except (OSError, ValueError) as e:
        say(f"NBK expectations unreadable: {e}"); return 2
    imgs = imgs or list(exp)
    if imgs[0] != CONTROL:
        say(f"NBK the control {CONTROL} must be graded first"); return 2
    worst = 0
    for img in imgs:
        if img not in exp:
            say(f"NBK {tree} {img}: no expectation in expected-vectors-{tree}.json"); return 2
        e = exp[img]
        r = read(sess, img)
        if r is None:
            say(f"NBK {tree} {img} NO DATA -> VOID from here"); return 2
        sr, sv = r
        if not (len(sr) == 1 and int(sr[0], 16) == e["sr"] and len(sv) == e["sr"]):
            say(f"NBK {tree} {img} VOID: SR {sr}, {len(sv)} values, want {e['sr']}"); return 2
        say(f"NBK {tree} {img} read: " + " ".join(f"{x:#x}" for x in sv))
        u = e.get("class_u_positions_1based", [])
        if u:
            say(f"NBK {tree} {img} class U (not graded): " + " ".join(f"{p}={sv[p - 1]:#x}" for p in u))
        bad = offs(sv, e)
        if img == CONTROL:
            if bad:
                say(f"NBK {tree} VOID: control off at (pos, read, want) {bad}"); return 2
            if not offs(sv, other[CONTROL]):
                say(f"NBK {tree} VOID: the control also equals {TREES[tree]}'s column"); return 2
            say(f"NBK {tree} {img} control EXACT")
            continue
        if bad:
            say(f"NBK {tree} {img} FAIL at (pos, read, want) {bad}"); worst = 1
        else:
            say(f"NBK {tree} {img} EXACT")
    say(f"NBK {tree} {['PASS', 'FAIL'][worst]} ({len(imgs)} images)")
    return worst


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    sys.exit(grade(a[0], a[1], a[2:] or None))


if __name__ == "__main__":
    main()
