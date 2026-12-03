#!/usr/bin/env bash
# run-arm.sh OUT: the nine virtual-runtime landing gates for one arm, with EVERY image the gates
# run built from that arm -- the contract programs and the applications alike.
#
#   env TREE=<the arm's llvm-capstone tree> PLATFORM=<dir: qemu-system-riscv64, images/, adapter/> \
#       HOOKS=<the arm's CV_TEST_HOOKS module .ko> LLVM=<compiler build dir: bin/, lib/clang> \
#       CROSS_GCC=<riscv64 Linux gcc, for the native references> \
#       [SDK=<an application SDK built from TREE>] [PHASE=all|build|gates] [GATES="hosted runtime ..."] \
#       [CPU_EXTRA=<QEMU -cpu extras; default the 32-slot gate set of the mode>] [QEMU_LOCK=<lock file>] \
#       [UNPINNED_PROBES=<built isolated mm fixtures>] [GATES="... unpinned-mm unpinned-mutants" (--mode on)] \
#       [APP_SQLITE=... APP_MRUBY=... APP_PERL=... APP_MEMCACHED=...] [JOBS=8] \
#       [FAST_FAULT=on|off (default off; needs --mode on): the module's unpinned_fast_fault parameter, the direct
#        handle_mm_fault path. Recorded in OUT/fast-fault and read back from every insmod's FAST_FAULT line.]
#     bash run-arm.sh --mode on|off OUT
#
# --mode off|on is the memory mode of the module under test, required, and it reaches ALL nine gates:
# every runner gets --unpinned for `on` (it loads the module with unpinned=1), and every runner
# echoes the mode the loaded module reports after each insmod (<GATE>_MEMORY_MODE:Y|N|A; A is a
# module without the parameter, which is pinned) and fails its own memory_mode_verified check when
# that is not the requested mode. The mode is recorded in OUT/mode, and at the end of the gates
# phase `compare.py --check-mode OUT` reads every gate's log back against it (a gate with no mode
# line, fewer lines than module loads, a line of the other mode, or a failed memory_mode_verified
# fails the arm). The nine gates may end with a non-zero rc, since compare.py compares their FAIL
# sets; the optional qualification gates (GATES=... unpinned-mm unpinned-mutants) may not: one that
# fails, or leaves no line, writes OPTIONAL_GATE_FAILED into SUMMARY.txt, the arm exits non-zero, and
# compare.py refuses any output whose SUMMARY.txt carries that or MODE_CHECK_FAILED. `on` needs the platform of
# unpinned/README.md: the patched kernel, the model with raw moves, and (default CPU_EXTRA)
# x-capstone-test-csrs=false,x-capstone-raw-moves=true.
#
# WHY THE APPLICATIONS ARE BUILT HERE. The runtime gate's sqlite/mruby/perl rows and the memcached
# gate used to take images prebuilt in a kit. Once the image ABI moved on, the launcher refused all
# of them (exit 126, "capstone-vexec: image: Exec format error") in the control and in the arm
# alike, so those rows "matched the control" without ever running, and a runtime or SDK change was
# never exercised by an application. Here each application is built from the arm's own tree, with
# the arm's SDK where its recipe takes one (sqlite, mruby) and with the SDK its recipe builds from
# the same tree where it builds its own (perl, memcached). images.sha256 records every image and
# every libc archive, so the SDK identity of each image can be read back.
#
# The APP_* overrides take a prebuilt image (APP_MEMCACHED: a build directory) instead. They exist for the positive
# control of compare.py (a deliberately stale image must make the verdict INCOMPLETE), not for a
# landing run. An application that fails to build is staged as an empty image: its row then does
# not execute, and compare.py reports it NOT RUN instead of letting the gate pass or match.
#
# MUSL_ARCHIVE=<musl-1.2.5.tar.gz> is passed through to every recipe's fetch-musl.sh, which checks its
# pinned SHA-256: one local archive instead of five downloads per arm.
#
# ROUTE=trap runs the gates on the trap route (Line B) instead of capstone_vm.ko: PLATFORM is then a trap kit
# (trap_gate.py make-kit: qemu-system-riscv64, images/{Image,fw_jump.elf,rootfs.cpio}, adapter/{capstone-vexec,
# capstone-job}), where the kernel's .dom loader runs every image. ROUTE defaults to module, and the module route is
# unchanged. On the trap route:
#   - every runner gets --route trap; HOOKS is not needed; --mode must be off and FAST_FAULT off: the module's memory
#     mode, fault path and supervisor slots do not exist, so CPU_EXTRA (default empty) may not name a module-route
#     property, and the slot readback gives way to the route readback: every runner prints TRAP_ROUTE:<sha256 of the
#     Image it booted> after its guest admitted protected programs, and every gate's lines must name the kit's
#     images/Image (OUT/trap-image). OUT/route records the route; compare.py reads it.
#   - pin-ahead and step-hooks are retired (as are unpinned-mm and unpinned-mutants): the default GATES is the other
#     seven, and asking for a retired gate is refused. pin-ahead.dom is not built.
#   - SDK, given or built from TREE, must be a trap SDK (its sdk.json codegen names -DCAPSTONE_RUNTIME_TRAP=1): TREE is
#     then a tree whose runtime has the trap route. Every image is checked against the trap loader's own checks
#     (trap_gate.py check-image) into BUILD.txt.
#   - TRAP_SERVER_USER=nobody|root (default nobody, the module route's 65534): the uid memcached's servers run as
#     (run-virtual.py --server-user). memcached does not start as root without -u, which needs /etc/passwd.
# The module route's build phase refuses a trap SDK, and on a TREE whose runtime builds trap images (CAPSTONE_RUNTIME_TRAP
# in its capstone/runtime/cmake) it needs SDK=<a module SDK>, APP_PERL and APP_MEMCACHED; see module_route_guard.
# PHASE=build stops after the images; PHASE=gates runs the gates on an OUT whose build finished.
# Compare two arms with compare.py CONTROL_OUT ARM_OUT. Gate arms share host ports (memcached's
# native reference): run them one after another, never two at once.
set -uo pipefail
[[ ${1:-} == --mode && ${2:-} =~ ^(on|off)$ ]] || { echo 'usage: run-arm.sh --mode on|off OUT (see the header)' >&2; exit 2; }
MODE=$2; shift 2
OUT=${1:?usage: run-arm.sh --mode on|off OUT (see the header)}
ROUTE=${ROUTE:-module}
[[ $ROUTE =~ ^(module|trap)$ ]] || { echo 'ROUTE must be module or trap' >&2; exit 2; }
: "${TREE:?TREE=<the arm tree>}" "${PLATFORM:?PLATFORM=<platform dir>}"
[[ $ROUTE == trap ]] || : "${HOOKS:?HOOKS=<hooks .ko>}"
: "${LLVM:?LLVM=<compiler build dir>}" "${CROSS_GCC:?CROSS_GCC=<riscv64 linux gcc>}"
PHASE=${PHASE:-all}
route=()
if [[ $ROUTE == trap ]]; then
  GATES=${GATES:-hosted runtime nodes malloc fp pthread memcached}
  route=(--route trap)
else
  GATES=${GATES:-hosted runtime nodes malloc pin-ahead fp pthread step-hooks memcached}
fi
JOBS=${JOBS:-8}
memory=()
[[ $MODE == off ]] || memory=(--unpinned)
FAST_FAULT=${FAST_FAULT:-off}
[[ $FAST_FAULT =~ ^(on|off)$ ]] || { echo 'FAST_FAULT must be on or off' >&2; exit 2; }
[[ $FAST_FAULT == off || $MODE == on ]] || { echo 'FAST_FAULT=on requires --mode on' >&2; exit 2; }
if [[ $ROUTE == trap ]]; then
  [[ $MODE == off ]] || { echo 'ROUTE=trap: the trap route has no memory mode; use --mode off' >&2; exit 2; }
  for retired in pin-ahead step-hooks unpinned-mm unpinned-mutants; do
    [[ " $GATES " != *" $retired "* ]] || { echo "ROUTE=trap: the $retired gate is retired on the trap route" >&2; exit 2; }
  done
  TRAP_SERVER_USER=${TRAP_SERVER_USER:-nobody}
  [[ $TRAP_SERVER_USER =~ ^(root|nobody)$ ]] || { echo 'TRAP_SERVER_USER must be root or nobody' >&2; exit 2; }
fi
if [[ " $GATES " == *" unpinned-mutants "* && $MODE != on ]]; then
  echo 'unpinned-mutants requires --mode on' >&2; exit 2
fi
if [[ " $GATES " == *" unpinned-mm "* ]]; then
  [[ $MODE == on && -n ${UNPINNED_PROBES:-} ]] || {
    echo 'unpinned-mm requires --mode on and UNPINNED_PROBES' >&2; exit 2;
  }
fi
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TREE=$(realpath "$TREE"); PLATFORM=$(realpath "$PLATFORM"); LLVM=$(realpath "$LLVM")
OUT=$(realpath -m "$OUT")
V=$TREE/capstone/runtime/virtual
P=$PLATFORM
B=$OUT/build
G=$OUT/gates
# The recipes read their inputs from the environment first: capstone-test-env.sh takes
# CAPSTONE_REPO_ROOT, CAPSTONE_CLANG and the other tool paths from it when set, capstone-cc prefers
# CAPSTONE_SDK over its own directory, perl prefers RUNTIME_REPO, and each port has its own knobs.
# An inherited value would build from another checkout, toolchain or SDK, so every such variable
# is cleared and the arm's own are set.
for v in $(compgen -e); do
  case $v in
    CAPSTONE_*|MRBD_*|PERLD_*|MC_*|SQLITE_*|PHP_*|MUSL_CACHE_ROOT|MUSL_SRC_DIR|MUSL_VERSION|RUNTIME_REPO) unset "$v" ;;
  esac
done
export CAPSTONE_REPO_ROOT=$TREE CAPSTONE_LLVM_BUILD_DIR=$LLVM CAPSTONE_LLVM_BIN=$LLVM/bin
export CAPSTONE_TMP_ROOT=$OUT/tmp JOBS

# A gate platform is real files: a symlink into another platform turns a later copy into a write
# to that platform, and lets two arms run one binary.
links=$(find "$P" ${HOOKS:+"$HOOKS"} -type l | head -3)
[[ -z $links ]] || { echo "platform has symlinks: $links" >&2; exit 2; }

# The module route's build refuses a trap SDK, and a TREE whose runtime builds trap images unless every image the
# TREE would build is given another way. A tree that defines CAPSTONE_RUNTIME_TRAP in its runtime's CMake (the trap
# route's tree: VirtualCodegen.cmake adds -DCAPSTONE_RUNTIME_TRAP=1 to every virtual compile, unconditionally) builds
# trap images for an SDK built from it, and perl's and memcached's recipes build their own SDK from TREE whatever SDK
# says. So on such a TREE the module route needs SDK=<a module SDK: an sdk.json whose codegen does not name
# -DCAPSTONE_RUNTIME_TRAP=1>, APP_PERL and APP_MEMCACHED; without them it stops here, before anything is built. The
# contract programs are still compiled from TREE's sources and headers, with the module SDK.
module_route_guard() {
  local trap_tree=
  grep -qs -- 'CAPSTONE_RUNTIME_TRAP' "$TREE/capstone/runtime/cmake/VirtualCodegen.cmake" \
    "$TREE/capstone/runtime/cmake/Application.cmake" && trap_tree=1
  if [[ -n ${SDK:-} ]] && grep -qs -- '-DCAPSTONE_RUNTIME_TRAP=1' "$SDK/sdk.json"; then
    echo "ROUTE=module: SDK=$SDK is a trap SDK (its sdk.json codegen names -DCAPSTONE_RUNTIME_TRAP=1): give a module SDK, or run ROUTE=trap" >&2
    exit 2
  fi
  [[ -n $trap_tree ]] || return 0
  local why="TREE=$TREE builds trap images (its capstone/runtime/cmake defines CAPSTONE_RUNTIME_TRAP)"
  if [[ -z ${SDK:-} ]]; then
    echo "ROUTE=module: $why, so an SDK built from it would be a trap SDK: give SDK=<a module SDK>, APP_PERL and APP_MEMCACHED, or run ROUTE=trap" >&2
    exit 2
  fi
  if [[ ! -f $SDK/sdk.json ]]; then
    echo "ROUTE=module: $why, and SDK=$SDK has no sdk.json to show it is a module SDK" >&2
    exit 2
  fi
  if [[ -z ${APP_PERL:-} || -z ${APP_MEMCACHED:-} ]]; then
    echo "ROUTE=module: $why, and perl's and memcached's recipes build their own SDK from TREE: give APP_PERL and APP_MEMCACHED (module images), or run ROUTE=trap" >&2
    exit 2
  fi
}

build_phase() {
  [[ $ROUTE == trap ]] || module_route_guard
  [[ ! -e $B ]] || { echo "$B exists: use a fresh OUT" >&2; exit 2; }
  mkdir -p "$B/img" "$CAPSTONE_TMP_ROOT"
  local S=$B/BUILD.txt; : > "$S"
  {
    echo "tree $TREE revision $(cat "$TREE/REVISION" 2>/dev/null || git -C "$TREE" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "clang $(sha256sum < "$(readlink -f "$LLVM/bin/clang")" | cut -c1-64)"
    echo "build_start $(date -u +%FT%TZ)"
  } >> "$S"
  # ---- the arm's SDK ----
  if [[ -z ${SDK:-} ]]; then
    if ( export MUSL_CACHE_ROOT=$B/musl-src; mkdir -p "$MUSL_CACHE_ROOT"
         musl=$(bash "$TREE/capstone/ports/musl-capstone/prepare-musl-capstone.sh" | tail -1) &&
         bash "$V/build-sdk.sh" "$B/sdk-build" "$musl" ) > "$B/sdk.log" 2>&1; then
      SDK=$B/sdk-build/sdk
    else
      echo "SDK BUILD FAILED (sdk.log)" >> "$S"; echo "build_end $(date -u +%FT%TZ)" >> "$S"; return 1
    fi
  fi
  SDK=$(realpath "$SDK"); echo "sdk $SDK" >> "$S"; printf '%s\n' "$SDK" > "$B/SDK"
  if [[ $ROUTE == trap ]] && ! grep -q -- '-DCAPSTONE_RUNTIME_TRAP=1' "$SDK/sdk.json" 2>/dev/null; then
    echo "SDK BUILD FAILED: $SDK is not a trap SDK (its sdk.json codegen has no -DCAPSTONE_RUNTIME_TRAP=1)" >> "$S"
    echo "build_end $(date -u +%FT%TZ)" >> "$S"; return 1
  fi
  # capstone-cc takes its configuration from CAPSTONE_SDK when that is set; perl's and memcached's
  # recipes set it to the SDK they build.
  export CAPSTONE_SDK=$SDK
  local cc=$SDK/capstone-cc inc=$TREE/capstone/runtime/include
  # ---- the contract images ----
  img() { "$@" >> "$B/images.log" 2>&1 || echo "IMAGE BUILD FAILED: $*" >> "$S"; }
  img "$cc" -O2 "$V/hosted-contract.c" -o "$B/img/hosted.dom"
  img "$cc" -O2 "$V/hosted-noreturn.c" -o "$B/img/noreturn.dom"
  img "$cc" -O1 -I"$inc" "$V/contract.c" -o "$B/img/contract.dom"
  img "$cc" -O1 -I"$inc" "$V/node-contract.c" -o "$B/img/node.dom"
  img "$cc" -I"$V" -I"$inc" "$V/malloc-contract.c" -o "$B/img/malloc.dom"
  img "$CROSS_GCC" -static -O1 -o "$B/img/native-hosted" "$V/hosted-contract.c"
  img "$CROSS_GCC" -static -O1 -o "$B/img/native-malloc" "$V/malloc-contract.c"
  [[ $ROUTE == trap ]] || img "$cc" -O1 -I"$inc" "$V/pin-ahead-contract.c" -o "$B/img/pin-ahead.dom" -lpthread
  img "$cc" -O1 -I"$inc" "$V/fp-contract.c" -o "$B/img/fp.dom" -lpthread
  img "$cc" -O1 -I"$inc" "$V/pthread-contract.c" -o "$B/img/pthread.dom" -lpthread
  # ---- the applications, in parallel, each from the arm's tree ----
  local ports=$TREE/capstone/ports pids=() app
  app_build() {   # app_build NAME CMD...: one log per application, its status in apps/NAME.status
    local name=$1; shift; local t0; t0=$(date +%s)
    ( "$@" ) > "$B/apps/$name.log" 2>&1
    printf '%s %s\n' $? $(( $(date +%s) - t0 )) > "$B/apps/$name.status"
  }
  mkdir -p "$B/apps"
  if [[ -z ${APP_SQLITE:-} ]]; then
    app_build sqlite bash -c 'set -e; src=$(bash "$1/sqlite/app/prepare-sources.sh" "$2/sqlite-source" | tail -1)
      SQLITE_HEAP=memsys5 bash "$1/sqlite/app/build-domain.sh" "$3" "$src" "$2/sqlite"' _ "$ports" "$B" "$SDK" & pids+=($!)
  fi
  if [[ -z ${APP_MRUBY:-} ]]; then
    app_build mruby env MRBD_ROOT="$B/mruby" MRBD_SDK="$SDK" MRBD_SUBLET=0 \
      bash "$ports/mruby/app/build-mruby-domain.sh" & pids+=($!)
  fi
  if [[ -z ${APP_PERL:-} ]]; then
    app_build perl env PERLD_ROOT="$B/perl" PERLD_PROFILE=virtual PERLD_SUBLET=0 \
      bash "$ports/perl/musl/build-perl-domain.sh" & pids+=($!)
  fi
  if [[ -z ${APP_MEMCACHED:-} ]]; then
    app_build memcached env -u MC_WORK bash "$ports/memcached/app/host/build-virtual.sh" "$B/memcached" & pids+=($!)
  fi
  for pid in "${pids[@]}"; do wait "$pid"; done
  # Resolve each application's image: built, given, or (failed build) an empty stand-in.
  resolve() {   # resolve NAME BUILT_PATH OVERRIDE
    local name=$1 built=$2 given=$3
    if [[ -n $given ]]; then
      printf '%s\n' "$(realpath "$given")" > "$B/apps/$name.image"; echo "app $name GIVEN $given" >> "$S"
    elif [[ $(cut -d' ' -f1 "$B/apps/$name.status") == 0 && -s $built ]]; then
      printf '%s\n' "$built" > "$B/apps/$name.image"
      echo "app $name BUILT in $(cut -d' ' -f2 "$B/apps/$name.status") s" >> "$S"
    else
      : > "$B/apps/$name.missing.dom"; printf '%s\n' "$B/apps/$name.missing.dom" > "$B/apps/$name.image"
      echo "APP BUILD FAILED: $name (rc $(cut -d' ' -f1 "$B/apps/$name.status" 2>/dev/null), apps/$name.log); staged as an empty image" >> "$S"
    fi
  }
  resolve sqlite "$B/sqlite/sqlite3.dom" "${APP_SQLITE:-}"
  resolve mruby "$B/mruby/src/mruby/build/capstone/bin/mruby" "${APP_MRUBY:-}"
  resolve perl "$B/perl/src/perl-5.36.3/perl" "${APP_PERL:-}"
  if [[ -n ${APP_MEMCACHED:-} ]]; then
    printf '%s\n' "$(realpath "$APP_MEMCACHED")" > "$B/apps/memcached.image"; echo "app memcached GIVEN $APP_MEMCACHED" >> "$S"
  elif [[ $(cut -d' ' -f1 "$B/apps/memcached.status") == 0 && -s $B/memcached/domain/memcached.dom ]]; then
    printf '%s\n' "$B/memcached" > "$B/apps/memcached.image"
    echo "app memcached BUILT in $(cut -d' ' -f2 "$B/apps/memcached.status") s" >> "$S"
  else
    echo "APP BUILD FAILED: memcached (rc $(cut -d' ' -f1 "$B/apps/memcached.status" 2>/dev/null), apps/memcached.log); the gate cannot stage" >> "$S"
  fi
  # ---- identities: every image and every libc archive the images were linked from ----
  {
    sha256sum "$B"/img/*
    for name in sqlite mruby perl; do sha256sum "$(cat "$B/apps/$name.image")" | sed "s|  |  [$name] |"; done
    if [[ -f $B/apps/memcached.image ]]; then
      m=$(cat "$B/apps/memcached.image")
      sha256sum "$m"/domain/memcached.dom "$m"/marker/memcached.dom "$m"/safety/memcached-safety-virtual.dom "$m"/pthread.dom 2>&1
    fi
    find "$(dirname "$SDK")/" "$B" -name 'libc-capstone*.a' -print0 2>/dev/null | sort -zu | xargs -0 -r realpath -z | sort -zu | xargs -0 -r sha256sum
  } > "$B/images.sha256"
  if [[ $ROUTE == trap ]]; then
    # The trap loader's own checks on every image the gates will run (a refusal also stops the gate's runner).
    local doms=("$B"/img/*.dom) name
    for name in sqlite mruby perl; do doms+=("$(cat "$B/apps/$name.image")"); done
    [[ -f $B/apps/memcached.image ]] && m=$(cat "$B/apps/memcached.image") && doms+=("$m"/domain/memcached.dom \
      "$m"/marker/memcached.dom "$m"/safety/memcached-safety-virtual.dom "$m"/pthread.dom)
    python3 "$V/trap_gate.py" check-image "${doms[@]}" 2>&1 | sed 's/^/IMAGE PREFLIGHT /' >> "$S"
  fi
  echo "build_end $(date -u +%FT%TZ)" >> "$S"
  touch "$B/BUILD_DONE"
}

gates_phase() {
  [[ -f $B/BUILD_DONE ]] || { echo "no finished build in $B" >&2; exit 2; }
  [[ ! -e $G ]] || { echo "$G exists: use a fresh OUT" >&2; exit 2; }
  mkdir -p "$G/tmp"
  export CAPSTONE_QEMU_LOCK=${QEMU_LOCK:-$OUT/qemu.lock} CAPSTONE_TMP_ROOT=$G/tmp
  local cpu_default=x-capstone-test-csrs=true,x-capstone-supervisor-slots=32
  [[ $MODE == off ]] || cpu_default=x-capstone-test-csrs=false,x-capstone-supervisor-slots=32,x-capstone-raw-moves=true
  [[ $ROUTE == module ]] || cpu_default=
  export CAPSTONE_QEMU_CPU_EXTRA=${CPU_EXTRA:-$cpu_default}
  printf '%s\n' "$MODE" > "$OUT/mode"
  if [[ $ROUTE == trap ]]; then
    gates_trap_route
    return
  fi
  printf '%s\n' "$FAST_FAULT" > "$OUT/fast-fault"
  # The runners read the request from the environment (memory_mode.py); run-arm.sh sets it, never the caller.
  if [[ $FAST_FAULT == on ]]; then export GATE_UNPINNED_FAST_FAULT=1; else unset GATE_UNPINNED_FAST_FAULT; fi
  printf '%s\n' "$CAPSTONE_QEMU_CPU_EXTRA" > "$OUT/cpu-extra"
  # The module's context capacity must equal the CPU's: capstone_vm.ko defaults to supervisor_slots=1 (what silicon
  # holds), and with no argument every thread create was refused on a 32-slot CPU ("thread create refused, 1
  # supervisor slot in use"; the pthread, runtime, fp and memcached gates failed on dev 634fd5531e99, 2026-11-25),
  # while a module with more slots than the CPU halts the guest at child entry. So the count is read from the CPU
  # argument the gates boot, exported to every runner (memory_mode.py adds supervisor_slots=<n> to each insmod and
  # logs SUPERVISOR_SLOTS:<n> after it), and read back from the guest logs at the end. No unambiguous count, no run.
  local slots
  slots=$(python3 -c '
import re, sys
found = set(re.findall(r"(?:^|,)x-capstone-supervisor-slots=([^,]*)", sys.argv[1]))
if len(found) != 1 or not next(iter(found)).isdigit() or int(next(iter(found))) < 1:
    sys.exit(1)
print(int(next(iter(found))))' "$CAPSTONE_QEMU_CPU_EXTRA") ||
    { echo "CPU_EXTRA must name x-capstone-supervisor-slots=<n> exactly once (got: $CAPSTONE_QEMU_CPU_EXTRA)" >&2; exit 2; }
  export GATE_SUPERVISOR_SLOTS=$slots
  printf '%s\n' "$slots" > "$OUT/supervisor-slots"
  sha256sum "$P/qemu-system-riscv64" "$P"/images/* "$P/adapter/capstone-vexec" "$P/adapter/capstone-job" \
    "$P/adapter/module/capstone_vm.ko" "$HOOKS" > "$OUT/platform.sha256"
  local plat=(--qemu "$P/qemu-system-riscv64" --images "$P/images") I=$B/img S=$G/SUMMARY.txt
  : > "$S"
  # The module the gates load for production behaviour carries none of the test hooks, and the
  # check can fire: the hooks module of the same arm does carry them (test_inject is in every
  # CV_TEST_HOOKS build, test_skip_* in the ones that have the broken-variant controls).
  local plain_hooks hooks_hooks
  plain_hooks=$(grep -a -c -E 'test_skip|test_inject|test_full_window|test_scrub' "$P/adapter/module/capstone_vm.ko")
  hooks_hooks=$(grep -a -c 'test_inject' "$HOOKS")
  printf '%s\n' "module-strings production_hook_strings=$plain_hooks hooks_module_control=$hooks_hooks" >> "$S"
  [[ $plain_hooks == 0 && $hooks_hooks -gt 0 ]] || echo "MODE_CHECK_FAILED module-strings: the production module carries test hooks, or the check cannot fire" >> "$S"
  gate() {
    local name=$1; shift
    [[ " $GATES " == *" $name "* ]] || return 0
    local s rc; s=$(date +%s); "$@" > "$G/$name.log" 2>&1; rc=$?
    printf '%-10s rc=%s %6ss\n' "$name" "$rc" $(( $(date +%s) - s )) >> "$S"
    # The nine ordinary gates may fail the way the control does (compare.py compares their FAIL sets);
    # a qualification gate that was asked for is a prerequisite and must succeed.
    case $name in
      unpinned-mm|unpinned-mutants) [[ $rc == 0 ]] || echo "OPTIONAL_GATE_FAILED $name rc=$rc" >> "$S" ;;
    esac
  }
  gate hosted python3 "$V/run-hosted.py" --adapter "$P/adapter" --application "$I/hosted.dom" \
    --noreturn "$I/noreturn.dom" --native "$I/native-hosted" "${plat[@]}" "${memory[@]}" --work "$G/hosted"
  gate runtime python3 "$V/run.py" --adapter "$P/adapter" --application "$I/contract.dom" \
    --sqlite "$(cat "$B/apps/sqlite.image")" --mruby "$(cat "$B/apps/mruby.image")" \
    --perl "$(cat "$B/apps/perl.image")" --record "$G/runtime.json" --timeout 900 "${plat[@]}" "${memory[@]}"
  gate nodes python3 "$V/run-nodes.py" --adapter "$P/adapter" --application "$I/node.dom" "${plat[@]}" "${memory[@]}" --work "$G/nodes"
  gate malloc python3 "$V/run-malloc.py" --adapter "$P/adapter" --application "$I/malloc.dom" \
    --native "$I/native-malloc" --sdk "$(cat "$B/SDK")" "${plat[@]}" "${memory[@]}" --work "$G/malloc"
  local pin_module=()
  [[ $MODE == off ]] || pin_module=(--module "$HOOKS")
  gate pin-ahead python3 "$V/run-pin-ahead.py" --adapter "$P/adapter" --application "$I/pin-ahead.dom" "${plat[@]}" "${memory[@]}" "${pin_module[@]}" --pthread-application "$I/pthread.dom" --work "$G/pin-ahead"
  gate fp python3 "$V/run-fp.py" --adapter "$P/adapter" --application "$I/fp.dom" "${plat[@]}" "${memory[@]}" --work "$G/fp"
  gate pthread python3 "$V/run-pthreads.py" --adapter "$P/adapter" --application "$I/pthread.dom" "${plat[@]}" "${memory[@]}" --work "$G/pthread"
  # The README's form: the pin-ahead image (contract.dom dies at VM_CONTRACT_FAIL:argv here).
  gate step-hooks python3 "$V/run-step-hooks.py" --adapter "$P/adapter" --module "$HOOKS" \
    --application "$I/pin-ahead.dom" "${plat[@]}" "${memory[@]}" --pthread-application "$I/pthread.dom" --work "$G/step-hooks"
  if [[ " $GATES " == *" unpinned-mutants "* ]]; then
    gate unpinned-mutants python3 "$V/unpinned/run-mutants.py" --adapter "$P/adapter" --module "$HOOKS" \
      --application "$I/pin-ahead.dom" --pthread-application "$I/pthread.dom" --qemu "$P/qemu-system-riscv64" --images "$P/images" --work "$G/unpinned-mutants"
  fi
  if [[ -n ${UNPINNED_PROBES:-} ]]; then
    gate unpinned-mm python3 "$V/unpinned/run-mm.py" "${plat[@]}" --module "$HOOKS" \
      --probes "$UNPINNED_PROBES" --work "$G/unpinned-mm"
  fi
  if [[ -f $B/apps/memcached.image ]]; then
    local m; m=$(cat "$B/apps/memcached.image")
    gate memcached python3 "$TREE/capstone/ports/memcached/app/host/run-virtual.py" --build "$m" \
      --adapter "$P/adapter" "${plat[@]}" --cross-cc "$CROSS_GCC" --pthread "$m/pthread.dom" "${memory[@]}" --work "$G/memcached"
  elif [[ " $GATES " == *" memcached "* ]]; then
    printf '%-10s NOT RUN (no memcached build)\n' memcached >> "$S"
  fi
  # A qualification gate that was asked for and left no line did not run.
  local opt
  for opt in unpinned-mm unpinned-mutants; do
    [[ " $GATES " == *" $opt "* ]] && ! grep -q "^$opt  *rc=" "$S" && echo "OPTIONAL_GATE_FAILED $opt did not run" >> "$S"
  done
  # The slot count every module load reports, read back against the CPU's from the text compare.py reads each
  # gate's mode lines from (compare.gate_texts). A gate with no SUPERVISOR_SLOTS line, or one of another count, fails
  # the arm the way a wrong memory mode does.
  python3 - "$HERE" "$OUT" "$slots" "$GATES" >> "$S" 2>&1 <<'PY' || echo "MODE_CHECK_FAILED supervisor_slots" >> "$S"
import pathlib, re, sys
sys.path.insert(0, sys.argv[1])
import compare
out, want, gates = pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4].split()
bad = []
for gate in gates:
    if gate in ('unpinned-mm', 'unpinned-mutants'):
        continue
    seen = [v for t in compare.gate_texts(out, gate) for v in re.findall(r'SUPERVISOR_SLOTS:(\w+)', t)]
    print(f'SLOTS {gate}: {len(seen)} line(s) {sorted(set(seen))} (CPU {want})')
    if not seen or set(seen) != {want}:
        bad.append(gate)
sys.exit(1 if bad else 0)
PY
  # The mode every gate's own log reports, read back against the requested one (a gate that
  # printed no mode line, or the other mode's, is a failed arm, not a comparable one).
  python3 "$HERE/compare.py" --check-mode "$OUT" >> "$S" 2>&1 || echo "MODE_CHECK_FAILED" >> "$S"
  echo "ARM_DONE $(date -u +%FT%TZ)" >> "$S"
  cat "$S"
  ! grep -q -E '^(MODE_CHECK_FAILED|OPTIONAL_GATE_FAILED)' "$S"
}

# The gates phase of the trap route (ROUTE=trap): the module's slot count, memory mode and hook-module checks give way
# to the trap kit's checks and the route readback; the seven gates take --route trap.
gates_trap_route() {
  python3 - "$V" "$CAPSTONE_QEMU_CPU_EXTRA" <<'PY' || { echo "ROUTE=trap: CPU_EXTRA names a module-route property" >&2; exit 2; }
import sys
sys.path.insert(0, sys.argv[1])
import trap_gate
trap_gate.cpu_string(extra=sys.argv[2])
PY
  python3 - "$V" "$P" <<'PY' || { echo "ROUTE=trap: PLATFORM is not a trap kit" >&2; exit 2; }
import sys
sys.path.insert(0, sys.argv[1])
import trap_gate
trap_gate.check_images(sys.argv[2] + '/images')
trap_gate.check_adapter(sys.argv[2] + '/adapter', job=True)
PY
  unset GATE_SUPERVISOR_SLOTS GATE_UNPINNED_FAST_FAULT
  printf '%s\n' "$FAST_FAULT" > "$OUT/fast-fault"
  printf '%s\n' "$CAPSTONE_QEMU_CPU_EXTRA" > "$OUT/cpu-extra"
  printf '%s\n' trap > "$OUT/route"
  local kernel; kernel=$(sha256sum < "$P/images/Image" | cut -c1-64)
  printf '%s\n' "$kernel" > "$OUT/trap-image"
  sha256sum "$P/qemu-system-riscv64" "$P"/images/* "$P/adapter/capstone-vexec" "$P/adapter/capstone-job" \
    > "$OUT/platform.sha256"
  local plat=(--qemu "$P/qemu-system-riscv64" --images "$P/images") I=$B/img S=$G/SUMMARY.txt
  : > "$S"
  gate() {
    local name=$1; shift
    [[ " $GATES " == *" $name "* ]] || return 0
    local s rc; s=$(date +%s); "$@" > "$G/$name.log" 2>&1; rc=$?
    printf '%-10s rc=%s %6ss\n' "$name" "$rc" $(( $(date +%s) - s )) >> "$S"
  }
  gate hosted python3 "$V/run-hosted.py" --adapter "$P/adapter" --application "$I/hosted.dom" \
    --noreturn "$I/noreturn.dom" --native "$I/native-hosted" "${plat[@]}" "${route[@]}" --work "$G/hosted"
  gate runtime python3 "$V/run.py" --adapter "$P/adapter" --application "$I/contract.dom" \
    --sqlite "$(cat "$B/apps/sqlite.image")" --mruby "$(cat "$B/apps/mruby.image")" \
    --perl "$(cat "$B/apps/perl.image")" --record "$G/runtime.json" --timeout 900 "${plat[@]}" "${route[@]}"
  gate nodes python3 "$V/run-nodes.py" --adapter "$P/adapter" --application "$I/node.dom" "${plat[@]}" "${route[@]}" --work "$G/nodes"
  gate malloc python3 "$V/run-malloc.py" --adapter "$P/adapter" --application "$I/malloc.dom" \
    --native "$I/native-malloc" --sdk "$(cat "$B/SDK")" "${plat[@]}" "${route[@]}" --work "$G/malloc"
  gate fp python3 "$V/run-fp.py" --adapter "$P/adapter" --application "$I/fp.dom" "${plat[@]}" "${route[@]}" --work "$G/fp"
  gate pthread python3 "$V/run-pthreads.py" --adapter "$P/adapter" --application "$I/pthread.dom" "${plat[@]}" "${route[@]}" --work "$G/pthread"
  if [[ -f $B/apps/memcached.image ]]; then
    local m; m=$(cat "$B/apps/memcached.image")
    gate memcached python3 "$TREE/capstone/ports/memcached/app/host/run-virtual.py" --build "$m" \
      --adapter "$P/adapter" "${plat[@]}" --cross-cc "$CROSS_GCC" --pthread "$m/pthread.dom" "${route[@]}" \
      --server-user "$TRAP_SERVER_USER" --work "$G/memcached"
  elif [[ " $GATES " == *" memcached "* ]]; then
    printf '%-10s NOT RUN (no memcached build)\n' memcached >> "$S"
  fi
  # The route every gate's guest reported, read back against the kit's Image from the text compare.py reads each
  # gate's lines from (compare.gate_texts): a gate with no TRAP_ROUTE line, or a line naming another Image, fails the
  # arm the way a missing SUPERVISOR_SLOTS line does on the module route.
  python3 - "$HERE" "$OUT" "$kernel" "$GATES" >> "$S" 2>&1 <<'PY' || echo "MODE_CHECK_FAILED trap_route" >> "$S"
import pathlib, re, sys
sys.path.insert(0, sys.argv[1])
import compare
out, want, gates = pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4].split()
bad = []
for gate in gates:
    seen = [v for t in compare.gate_texts(out, gate) for v in re.findall(r'^TRAP_ROUTE:(\S*)\s*$', t, re.M)]
    print(f'TRAP_ROUTE {gate}: {len(seen)} line(s) {sorted(set(seen))} (Image {want[:16]})')
    if not seen or set(seen) != {want}:
        bad.append(gate)
sys.exit(1 if bad else 0)
PY
  python3 "$HERE/compare.py" --check-mode "$OUT" >> "$S" 2>&1 || echo "MODE_CHECK_FAILED" >> "$S"
  echo "ARM_DONE $(date -u +%FT%TZ)" >> "$S"
  cat "$S"
  ! grep -q -E '^(MODE_CHECK_FAILED|OPTIONAL_GATE_FAILED)' "$S"
}

case "$PHASE" in
  all) build_phase && gates_phase ;;
  build) build_phase ;;
  gates) gates_phase ;;
  *) echo "PHASE=$PHASE? (all, build, gates)" >&2; exit 2 ;;
esac
