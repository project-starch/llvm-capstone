#!/usr/bin/env python3
"""grade-selftest.py: every branch of grade-ik-probe.py against synthetic captures, before any board run. It copies the
grader and seals.json into a temporary directory, writes a synthetic expected-vector.json there (it never reads the
kit's), and checks each case's exit status and verdict line. Exit 0 = every case as expected."""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPS = 8
INSTRET = [100000, 100008, 166000, 166008]


def vec(c24=1550, w24=2, line_cyc=30, instret=None, reps=REPS):
    """21 values: C24, W24, C40, W40 x (cycles, instret, ev1, ev16, ev15), then REPS. Sums over the reps."""
    ins = instret or INSTRET
    out = []
    for i, m in enumerate([c24, w24, c24 * 5 // 3, c24 * 5 // 3]):
        miss = m * reps
        out += [ins[i] + miss * line_cyc, ins[i], miss, ins[i] // 2, miss * (line_cyc - 2)]
    return out + [reps]


def cap(values, sr=None, splice=False):
    sr = len(values) if sr is None else sr
    lines = ["BEGIN K", f"SR {sr:016x}"]
    for j, v in enumerate(values):
        pre = "[   12.345678] rcu: tick " if splice and j == 7 else ""
        lines.append(f"{pre}SV {v:016x}")
    return "\n".join(lines + ["CAP_PASS", ""])


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ikp-selftest-"))
    for f in ("grade-ik-probe.py", "seals.json"):
        shutil.copy(HERE / f, tmp / f)
    json.dump({"instret_sums": INSTRET, "reps": REPS}, open(tmp / "expected-vector.json", "w"))
    g = [sys.executable, str(tmp / "grade-ik-probe.py")]

    def sess(name, text, sub="ik-probe"):
        d = tmp / name / sub; d.mkdir(parents=True)
        if text is not None:
            (d / "uart.txt").write_text(text)
        return str(tmp / name)

    def sess2(name, text, sub):  # a second capture directory in an existing session
        d = tmp / name / sub; d.mkdir(parents=True); (d / "uart.txt").write_text(text)
        return str(tmp / name)

    cases = [  # (label, argv tail, expected exit, a substring the output must contain)
        ("pass-16", [sess("p16", cap(vec())), "b42c8c644"], 0, "AS PREDICTED"),
        ("pass-64", [sess("p64", cap(vec(c24=390, line_cyc=36))), "8b8bb0ae8"], 0, "AS PREDICTED"),
        ("nn-layout", [sess("nn", cap(vec(c24=390, line_cyc=36)), "05-ik-probe"), "8b8bb0ae8"], 0, "AS PREDICTED"),
        ("two-captures", [sess("two", cap(vec()), "05-ik-probe") and sess2("two", cap(vec()), "06-ik-probe"), "b42c8c644"],
         2, "NO DATA"),
        ("spliced", [sess("spl", cap(vec(), splice=True)), "b42c8c644"], 0, "AS PREDICTED"),
        ("no-capture", [sess("nocap", None), "b42c8c644"], 2, "NO DATA"),
        ("sr-wrong", [sess("sr", cap(vec(), sr=20)), "b42c8c644"], 2, "VOID"),
        ("short", [sess("short", cap(vec()[:20], sr=21)), "b42c8c644"], 2, "VOID"),
        ("reps", [sess("reps", cap(vec()[:20] + [7])), "b42c8c644"], 2, "REPS"),
        ("fail-e", [sess("fe", cap(vec(instret=[100001] + INSTRET[1:]))), "b42c8c644"], 1, "FAIL-E"),
        ("line-64-on-16", [sess("l1", cap(vec(c24=390))), "b42c8c644"], 1, "MISS (line)"),
        ("line-16-on-64", [sess("l2", cap(vec())), "02aef4d75"], 1, "MISS (line)"),
        ("warm", [sess("warm", cap(vec(w24=5))), "b42c8c644"], 1, "MISS (warm)"),
        ("unknown-seal", [str(tmp / "p16"), "deadbeef0"], 2, "unknown seal"),
        ("comment-key", [str(tmp / "p16"), "_comment"], 2, "unknown seal"),
        ("k-pair", ["--k", str(tmp / "p16"), "b42c8c644", str(tmp / "p64"), "8b8bb0ae8"], 0, "IKP k = "),
        ("k-order", ["--k", str(tmp / "p64"), "8b8bb0ae8", str(tmp / "p16"), "b42c8c644"], 2, "need a 16-byte seal"),
    ]
    bad = 0
    for label, args, want_rc, want in cases:
        r = subprocess.run(g + args, capture_output=True, text=True)
        ok = r.returncode == want_rc and want in r.stdout
        bad += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {label}: rc {r.returncode} (want {want_rc}); "
              f"{r.stdout.strip().splitlines()[-1] if r.stdout.strip() else '(no output)'}")
    # The k value must be the arithmetic of the two P readings: P = line_cyc exactly in these fixtures.
    r = subprocess.run(g + ["--k", str(tmp / "p16"), "b42c8c644", str(tmp / "p64"), "8b8bb0ae8"], capture_output=True, text=True)
    k_ok = "= 1.00 cycles per extra beat" in r.stdout
    bad += not k_ok
    print(f"{'OK  ' if k_ok else 'FAIL'} k-value: (36 - 30) / 6 = 1.00")
    # The kit's own expected-vector.json, when present, must be readable by the grader's schema.
    ev = HERE / "expected-vector.json"
    if ev.exists():
        e = json.load(open(ev)); s_ok = len(e["instret_sums"]) == 4 and int(e["reps"]) == REPS
        bad += not s_ok
        print(f"{'OK  ' if s_ok else 'FAIL'} kit expected-vector.json schema")
    shutil.rmtree(tmp)
    print(f"SELFTEST {'PASS' if not bad else 'FAIL'}: {bad} failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
