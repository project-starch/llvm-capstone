#!/usr/bin/env python3
"""Compile every musl .c file with the Capstone pure-cap clang and tally the result.

This is the runnable check for the port: it says how many of musl's sources the
compiler accepts, and it FAILS if that number regresses.

Three properties it deliberately has, because a survey that cannot fail is not
evidence (CLAUDE.md, "A CLEAN result is not evidence until the check is known to
fire"):

  * "no data" is an ERROR, not a zero. An unprepared tree, a missing clang or an
    empty file list exits non-zero and says where it looked.
  * POSITIVE CONTROLS. One file that must compile and one that must not. If
    either flips, the harness reports ERROR rather than a number, because a
    flipped control means the flags or the tree are not what we think.
  * Foreign-architecture sources are excluded explicitly and the count of what
    was dropped is printed, so the denominator is never quietly inflated.

Usage:  survey-musl-capstone.py <musl-src-dir> [--expect-ok N] [--jobs N]
"""

import argparse
import collections
import concurrent.futures
import os
import shlex
import pathlib
import re
import subprocess
import sys

# Pinned baseline: the OK count this port is known to reach. Raise it when a
# patch improves things (that is the point), never lower it to make a run pass.
BASELINE_OK = 1343

# RAISED 2026-09-16, 1270 -> 1355, measured against clang built from f7b50f081ca4 (dev plus
# three commits, only one of which touches the backend and it is an unrelated ra-spill fix).
# The long-double/i128 work this port was waiting for has landed: fmodl.c, powl.c and
# csqrtl.c were built ONE AT A TIME with these flags, not inferred from a total. If a
# dev-built compiler reports 1270 again, that is the first thing to check and the number
# above is where it will say so.
#
# RESET 2026-11-02, 1355 -> 1343 (physical) and the virtual default 1361 -> 1349: the SOURCE
# POPULATION changed, not what the compiler can do. src/math/capstone64 (the arch's hardware
# math, 12 files) now replaces its 12 generic and 12 riscv64 namesakes under musl's
# REPLACED_OBJS rule (see main()), so the survey sees 1349 files instead of 1361 (+12 - 24);
# the 24 dropped were duplicate definitions of those same 12 symbols. Measured with a dev
# b9dd0ccc clang plus that change: virtual surveyed 1349 / compiled 1349 / failed 0;
# physical surveyed 1349 / compiled 1343 / failed 6, all six src/malloc/mallocng (the
# MUST_FAIL control, as before). Every file that compiled before still compiles.

# A file that MUST compile, and a file that MUST NOT, with the reason it fails.
CONTROL_MUST_PASS = "src/stdlib/abs.c"
# RETIRED 2026-08-21: src/string/strlen.c. It was the MUST_FAIL control on the grounds that
# `(uintptr_t)s % ALIGN` could not compile -- and it now compiles cleanly, verified by
# building that one file directly rather than inferred from a survey total. The word-at-a-time
# string routines it was keyed to were NOT replaced, so it flipped for some other reason and
# the premise no longer holds. WHY it flipped is not established and is not worth a control
# that lies in the meantime: a MUST_FAIL arm that always reports ERROR teaches everyone to
# ignore the survey, which costs more than the drift it was meant to catch.
#
# The replacement fails for a reason that is documented and durable: long double lowers to a
# 128-bit shift, which this target cannot do while MVT::i128 is the capability carrier. It
# will keep failing until the capability-MVT work (Tier 3) lands, and retiring it then is
# again a deliberate act rather than a surprise.
# RETIRED 2026-09-16: src/math/fmodl.c. It was the MUST_FAIL control on the grounds that long
# double lowers to a 128-bit shift this target cannot do while MVT::i128 carries capabilities.
# That is no longer true -- the file compiles, verified by building it directly with these
# flags rather than read off a survey total, together with powl.c and csqrtl.c. All 39
# long-double files this control stood for are gone from the failure list. Retiring it is the
# deliberate act the previous retirement note asked for, not a workaround: leaving it in makes
# the survey report ERROR on every run, which is how a gate teaches people to ignore it.
#
# The replacement fails for a reason that is structural rather than a missing backend feature:
# mallocng derives a static assert from sizeof(void*), and a 16-byte pointer makes the assert
# expression zero, so the negative-size array reports "array is too large (2^64-1 elements)".
# The virtual profile now ports this layout while preserving UNIT=16 and
# requires the control to PASS. The physical profile keeps the upstream layout
# and its failure control. Virtual mallocng runs in the Capstone application.
CONTROL_MUST_FAIL = "src/malloc/mallocng/malloc.c"

FOREIGN_ARCH_KEEP = {"riscv64", "capstone64", "generic"}


def compile_flags(musl: pathlib.Path, virtual: bool = False) -> list[str]:
    return [
        "-target", "capstone64-unknown-elf",
        "-Xclang", "-target-feature", "-Xclang", "+m",
        # The A extension: musl's riscv64 atomics are lr.d/sc.d. Without this
        # 35 files fail on "instruction requires the following: 'Zalrsc'",
        # which is a missing flag, not a porting problem.
        "-Xclang", "-target-feature", "-Xclang", "+a",
        # syscall_arg_t is a POINTER on this target, because no capability-integer
        # type exists and only a pointer carries a tag (see arch-capstone64/
        # syscall_arch.h). musl passes plain ints to those parameters at call
        # sites that do not go through __scc, and clang has made that conversion
        # an error rather than a warning. Allowing it is the same latitude a
        # __uintcap_t would give for free; 539 files fail without it.
        "-Wno-int-conversion",
        "-std=c99", "-nostdinc", "-ffreestanding", "-fno-builtin",
        "-D_XOPEN_SOURCE=700",
        f"-I{musl}/arch/capstone64",
        f"-I{musl}/arch/generic",
        f"-I{musl}/obj/src/internal",
        f"-I{musl}/src/include",
        f"-I{musl}/src/internal",
        f"-I{musl}/obj/include",
        f"-I{musl}/include",
        # The virtual profile's libc at -O2, as musl's own build and the Plain arm's libc (until
        # 2026-11-08 -O1). Measured: spec-cpu2017/results/2026-11-05-minimal-mallocng (gcc -0.50 %,
        # PHP -0.5 to -0.6 %) and docs/history/08-11-2026_15-40-00_perl-allocator-excess.md (perlbench
        # test -0.43 %). The physical profile compiles the same 1343 files at -O2 but has not been run
        # there, so it stays at -O1.
        "-O2" if virtual else "-O1", "-w",
    ] + shlex.split(os.environ.get("MUSL_CAPSTONE_EXTRA_CFLAGS", ""))
    # MUSL_CAPSTONE_EXTRA_CFLAGS is APPENDED, never a replacement, and empty when unset, so the
    # default archive is unchanged. B0 (docs/plans/b0-silicon-delegated-runtime.md) builds the
    # gp-captable LTO archive with it: -flto, the four silicon -mllvm options and
    # -DCAPSTONE_GP_CAPTABLE_ABI=1. Under -flto the -mllvm options do nothing at compile time; the
    # link re-passes them as --plugin-opt.


def bucket(message: str) -> str:
    # An LLVM assertion labels itself; use its text rather than a rule per case.
    # The assertion sits ~190 chars into the line (after the source path), which
    # is why the captured line must not be truncated before bucketing.
    assertion = re.search(r"Assertion `(.+?)' failed", message)
    if assertion:
        return "backend assert: " + assertion.group(1)[:80]
    if "materialize arbitrary" in message:
        return "backend: cannot materialize >64-bit constant (pointer via integer)"
    if "Cannot select" in message:
        return "backend: Cannot select (i128 integer op on a capability)"
    if "long_double_incorrectly" in message:
        return "long double: compiler and bits/float.h disagree"
    if "array is too large" in message:
        return "static assert: sizeof(void*) assumption (mallocng)"
    if "Unable to legalize non-vector shift" in message:
        return "backend: i128 shift (long double)"
    # SAME BUCKET, NEW TEXT. b8ffedb2bb90 replaced the legalizer's assertion with a real
    # DiagnosticInfoUnsupported, so the string above stopped matching and 25 files silently
    # re-bucketed as "other:" -- the failures were unchanged, only their label moved. A
    # classifier keyed to one spelling of a message it does not own is a standing hazard;
    # both spellings are matched so the historical numbers stay comparable across that commit.
    if "cannot lower a 128-bit right shift" in message:
        return "backend: i128 shift (long double)"
    if "Too many bits for" in message:
        return "backend: APInt >64 bits (long double / capability constant)"
    if "exit code 134" in message:
        return "backend: crash, assertion text not captured"
    stripped = re.sub(r"^.*?error: ", "", message)
    return "other: " + stripped[:70]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("musl_dir")
    parser.add_argument("--profile", choices=("physical", "virtual"), default="virtual",
                        help="virtual (the default): representable gp, within-PCC calls and "
                             "hardware F and D, as virtual C compiles; physical: the "
                             "physical profile's code")
    parser.add_argument("--expect-ok", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=min(16, (os.cpu_count() or 4)))
    parser.add_argument("--list-failures", action="store_true")
    parser.add_argument("--objects", metavar="DIR",
                        help="also keep the object files, so an archive can be "
                             "built from whatever compiles. The flags and the "
                             "file set then have exactly one definition, here.")
    args = parser.parse_args()

    virtual = args.profile == "virtual"
    if args.expect_ok is None:
        args.expect_ok = 1349 if virtual else BASELINE_OK
    musl = pathlib.Path(args.musl_dir).resolve()
    clang = os.environ.get("CAPSTONE_CLANG")
    if not clang or not pathlib.Path(clang).exists():
        print(f"ERROR: CAPSTONE_CLANG not set or missing: {clang!r}", file=sys.stderr)
        return 2
    for needed in ("arch/capstone64/syscall_arch.h", "obj/include/bits/alltypes.h"):
        if not (musl / needed).is_file():
            print(f"ERROR: tree not prepared, missing {musl / needed}\n"
                  f"       run prepare-musl-capstone.sh first", file=sys.stderr)
            return 2

    foreign = set(os.listdir(musl / "arch")) - FOREIGN_ARCH_KEEP
    every = sorted((musl / "src").rglob("*.c"))
    if not every:
        print(f"ERROR: no .c files found under {musl / 'src'}", file=sys.stderr)
        return 2
    files = [f for f in every
             if not (set(f.relative_to(musl).parts) & foreign)]
    dropped = len(every) - len(files)
    if not files:
        print(f"ERROR: every source was filtered out as foreign-arch", file=sys.stderr)
        return 2

    # musl's REPLACED_OBJS rule: a source under the arch directory
    # src/<group>/capstone64/<base>.c replaces the generic src/<group>/<base>.c.
    # This survey compiles every kept directory rather than running musl's
    # Makefile, so without this an arch source and its generic namesake (and the
    # upstream riscv64 namesake, which is kept for its headers/asm but whose math
    # .c files only ever fall back to the generic C) all land in the archive and
    # which one a program links is left to ar member order. Apply the rule here so
    # exactly one definition of sqrt()/fabs()/... survives: the capstone64 one.
    provided = set()
    for f in files:
        parts = f.relative_to(musl).parts
        if len(parts) >= 4 and parts[0] == "src" and parts[2] == "capstone64":
            provided.add((parts[1], parts[-1]))

    def superseded(f: pathlib.Path) -> bool:
        parts = f.relative_to(musl).parts
        if len(parts) == 3 and parts[0] == "src":            # generic src/G/base.c
            return (parts[1], parts[2]) in provided
        if len(parts) >= 4 and parts[0] == "src" and parts[2] == "riscv64":
            return (parts[1], parts[-1]) in provided
        return False

    replaced = [f for f in files if superseded(f)]
    files = [f for f in files if not superseded(f)]
    if replaced:
        print(f"replaced       {len(replaced)} generic/riscv64 source(s) by their "
              f"capstone64 arch form ({', '.join(sorted(str(f.relative_to(musl)) for f in replaced))})")

    flags = compile_flags(musl, virtual)

    def movc_feature() -> str:
        """runtime/cmake/VirtualCodegen.cmake's CAPSTONE_VIRTUAL_MOVC_KEEP, from the environment (default on)."""
        keep = os.environ.get("CAPSTONE_VIRTUAL_MOVC_KEEP", "ON").upper() not in ("OFF", "0", "FALSE", "NO")
        return ("+" if keep else "-") + "movc-keeps-integer-source"

    def float_abi() -> str:
        """runtime/cmake/VirtualCodegen.cmake's CAPSTONE_VIRTUAL_FLOAT_ABI, from the environment (default lp64)."""
        abi = os.environ.get("CAPSTONE_VIRTUAL_FLOAT_ABI", "lp64")
        if abi not in ("lp64", "lp64d"):
            raise SystemExit(f"CAPSTONE_VIRTUAL_FLOAT_ABI is lp64 or lp64d, not {abi!r}")
        return abi

    if virtual:
        # The virtual code generation of runtime/cmake/VirtualCodegen.cmake: libm
        # and the rest run F and D in hardware under the profile's calling
        # convention (CAPSTONE_VIRTUAL_FLOAT_ABI, lp64 or lp64d), and MOVC keeps
        # an untagged source (+movc-keeps-integer-source, Q-04).
        flags += ["-mllvm", "-capstone-gp-free", "-mllvm", "-capstone-image-gp",
                  "-Xclang", "-target-feature", "-Xclang", "+f",
                  "-Xclang", "-target-feature", "-Xclang", "+d",
                  "-Xclang", "-target-abi", "-Xclang", float_abi(),
                  "-Xclang", "-target-feature", "-Xclang", movc_feature(),
                  "-DCAPSTONE_MUSL_MALLOC=1", "-DCAPSTONE_RUNTIME_TRAP=1"]

    objdir = pathlib.Path(args.objects).resolve() if args.objects else None

    def compile_one(path: pathlib.Path) -> tuple[str, bool, str]:
        rel = str(path.relative_to(musl))
        if objdir is None:
            out = "/dev/null"
        else:
            obj = objdir / (rel[:-2].replace("/", "_") + ".o")
            obj.parent.mkdir(parents=True, exist_ok=True)
            out = str(obj)
        done = subprocess.run([clang, *flags, "-c", str(path), "-o", out],
                              capture_output=True, text=True)
        if done.returncode == 0:
            return rel, True, ""
        # An LLVM assertion failure prints "Assertion `...' failed." and only
        # then a generic "error: ... exit code 134". Matching on "error:" alone
        # buckets every backend crash as "unknown", which is how 62 files ended
        # up in one meaningless pile on the first run. Prefer the specific line.
        lines = done.stdout.splitlines() + done.stderr.splitlines()
        first = next((l for l in lines
                      if "error in backend:" in l or "Assertion" in l
                      or "UNREACHABLE" in l), None)
        if first is None:
            first = next((l for l in lines if "error:" in l), "<no error line>")
        return rel, False, first[:400]

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(compile_one, files))

    ok = [r for r in results if r[1]]
    bad = [r for r in results if not r[1]]
    by_path = {r[0]: r[1] for r in results}

    print(f"musl tree      {musl}")
    print(f"compiler       {clang}")
    # The count is a property of the COMPILER as much as of the port, and the two move
    # independently: this survey jumped 1270 -> 1355 on a backend change nobody re-ran it for.
    # Printing the revision makes a future disagreement attributable instead of a mystery.
    try:
        ver = subprocess.run([clang, "--version"], capture_output=True, text=True, timeout=30).stdout
        rev = re.search(r"\(([^()]*\s+)?([0-9a-f]{40})\)", ver)
        print(f"compiler rev   {rev.group(2) if rev else 'unknown'}")
    except Exception as e:
        print(f"compiler rev   unavailable ({e})")
    print(f"surveyed       {len(files)} files ({dropped} foreign-arch sources excluded)")
    print(f"compiled       {len(ok)}")
    print(f"failed         {len(bad)}   ({100 * len(ok) / len(files):.1f}% ok)")

    print("\nfailures by cause:")
    for cause, count in collections.Counter(bucket(r[2]) for r in bad).most_common():
        print(f"  {count:5d}  {cause}")
    print("\nfailures by directory:")
    for where, count in collections.Counter(
            str(pathlib.PurePath(r[0]).parent) for r in bad).most_common(15):
        print(f"  {count:5d}  {where}")
    if args.list_failures:
        print("\nfailing files:")
        for r in sorted(bad):
            print(f"  {r[0]}\n      {r[2]}")

    status = 0
    for control, must_pass in ((CONTROL_MUST_PASS, True), (CONTROL_MUST_FAIL, virtual)):
        got = by_path.get(control)
        if got is None:
            print(f"\nERROR: control {control} was not surveyed at all", file=sys.stderr)
            status = 2
        elif got is not must_pass:
            print(f"\nERROR: control {control} expected "
                  f"{'PASS' if must_pass else 'FAIL'} but got "
                  f"{'PASS' if got else 'FAIL'}.\n"
                  f"       The harness is not measuring what it claims. If this is an "
                  f"intended improvement, retire the control deliberately.",
                  file=sys.stderr)
            status = 2
    if status:
        return status

    if len(ok) < args.expect_ok:
        print(f"\nREGRESSION: {len(ok)} compiled, baseline is {args.expect_ok}",
              file=sys.stderr)
        return 1
    if len(ok) > args.expect_ok:
        print(f"\nIMPROVED: {len(ok)} compiled, baseline is {args.expect_ok}. "
              f"Raise BASELINE_OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
