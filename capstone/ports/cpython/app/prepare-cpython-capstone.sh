#!/usr/bin/env bash
# Prepare a CPython 3.13.7 tree configured for a musl capstone64 application on
# the virtual Capstone profile. There is one heap: musl's mallocng, compiled for
# Capstone (musl-patches/0009), which bounds each object and
# retires its lifetime on free. The physical domain's level0 and Sublet heaps
# are not built for CPython.
#
#   1. the verified source archive, unpacked outside the repository
#   2. a native CPython 3.13.7 (configure requires one for a cross build: it
#      regenerates and freezes modules)
#   3. musl as libc-capstone.a, the port runtime, and compiler-rt's builtins,
#      all built by the compiler under test
#   4. a link check that must pass for a libc symbol and FAIL for a missing one,
#      because configure's HAVE_* answers are only as good as that link
#   5. CPython's own configure, cross, against all of the above
#
# Prints the configured build directory as its last line. Everything it writes
# lives under $CPY_ROOT (default $CAPSTONE_TMP_ROOT/cpython-interpreter).
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PORTS_DIR=$(cd -- "$SCRIPT_DIR/../.." && pwd)
source "$PORTS_DIR/../tests/capstone-test-env.sh" >/dev/null

[[ ${CAPSTONE_APPLICATION_PROFILE:-virtual} == virtual ]] || {
  echo "CPython builds only for the virtual profile (musl mallocng);" \
       "CAPSTONE_APPLICATION_PROFILE=$CAPSTONE_APPLICATION_PROFILE" >&2; exit 2; }
[[ -z ${CPYD_HEAP:-} ]] || {
  echo "CPYD_HEAP=$CPYD_HEAP: CPython has one heap, musl mallocng; CPY_SUBLET=1 selects" \
       "pymalloc's Sublet protection (patch 0014) on top of it" >&2; exit 2; }
export CAPSTONE_APPLICATION_PROFILE=virtual

REPO_ROOT=$CAPSTONE_REPO_ROOT
CPY_ROOT=${CPY_ROOT:-$CAPSTONE_TMP_ROOT/cpython-interpreter}
CPY_VERSION=3.13.7
CPY_SHA256=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha256"])' "$SCRIPT_DIR/upstream.json")
CPY_URL=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["url"])' "$SCRIPT_DIR/upstream.json")
CPY_ARCHIVE=${CPY_ARCHIVE:-$CPY_ROOT/download/Python-$CPY_VERSION.tgz}
CPY_SRC=$CPY_ROOT/src/Python-$CPY_VERSION
BUILD_DIR=$CPY_ROOT/build
LLVM_AR=${CAPSTONE_LLVM_AR:-$CAPSTONE_LLVM_BIN/llvm-ar}
log() { printf '[prepare] %s\n' "$*" >&2; }

for tool in "$CAPSTONE_CLANG" "$CAPSTONE_LD_LLD" "$LLVM_AR"; do
  [[ -x "$tool" ]] || { echo "missing tool: $tool (set CAPSTONE_LLVM_BUILD_DIR)" >&2; exit 2; }
done
mkdir -p "$CPY_ROOT"/{download,src,runtime,builtins}

# ---- 1. source ----------------------------------------------------------
[[ -f "$CPY_ARCHIVE" ]] || curl -fL "$CPY_URL" -o "$CPY_ARCHIVE"
got=$(sha256sum "$CPY_ARCHIVE" | cut -d' ' -f1)
[[ "$got" == "$CPY_SHA256" ]] || { echo "CPython archive SHA-256 mismatch: $got" >&2; exit 2; }
# Always from the archive: a tree left behind by an earlier run may carry
# regenerated files, and the survey must not depend on history.
rm -rf "$CPY_SRC"
tar -xzf "$CPY_ARCHIVE" -C "$CPY_ROOT/src"
# patches/ in order. CPY_PATCHES=none measures upstream as released, which is
# the number every patch has to be argued against.
#
# 0014 is pymalloc's Sublet protection and applies only with CPY_SUBLET=1, on
# top of 0009: obmalloc hands out each block as a child lifetime of its arena
# (CDERIVE) and revokes it on free (CREVOKE). The stock arm is the same tree
# without it.
APPLIED=()
if [[ "${CPY_PATCHES:-all}" != none ]]; then
  for p in "$SCRIPT_DIR"/patches/cpython-$CPY_VERSION-*.patch; do
    [[ -e "$p" ]] || continue
    [[ "$(basename "$p")" == *-0014-* && "${CPY_SUBLET:-0}" != 1 ]] && continue
    patch -d "$CPY_SRC" --batch --forward --fuzz=0 -p1 < "$p" >/dev/null \
      || { echo "patch did not apply: $p" >&2; exit 2; }
    APPLIED+=("$(basename "$p")")
  done
fi
log "patches applied: ${#APPLIED[@]} ${APPLIED[*]:-}"

# ---- 2. native build python ---------------------------------------------
BUILD_PYTHON=${CPY_BUILD_PYTHON:-$CPY_ROOT/build-python/python}
# From the release as published, not from the patched tree: the patches are for
# the target, and 0014 makes obmalloc.c use Capstone instructions, which no host
# compiler accepts -- a native build from the CPY_SUBLET=1 tree cannot build. Every
# patch touches C sources and headers only, so the modules this interpreter
# freezes are the same either way.
if [[ ! -x "$BUILD_PYTHON" ]]; then
  log "building native CPython $CPY_VERSION from the unpatched release"
  rm -rf "$CPY_ROOT/src-native" "$CPY_ROOT/build-python"
  mkdir -p "$CPY_ROOT/src-native" "$CPY_ROOT/build-python"
  tar -xzf "$CPY_ARCHIVE" -C "$CPY_ROOT/src-native"
  (cd "$CPY_ROOT/build-python" && "$CPY_ROOT/src-native/Python-$CPY_VERSION/configure" >configure.log 2>&1 \
     && make -j"${CPY_JOBS:-8}" >make.log 2>&1) \
    || { tail -20 "$CPY_ROOT/build-python/make.log" >&2; echo "native CPython build failed" >&2; exit 2; }
fi
bv=$("$BUILD_PYTHON" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')
[[ "$bv" == "$CPY_VERSION" ]] || { echo "build python is $bv, need $CPY_VERSION" >&2; exit 2; }

# The float calling convention: runtime/cmake/VirtualCodegen.cmake's CAPSTONE_VIRTUAL_FLOAT_ABI, which the
# application SDK and musl's build read too; lld refuses to link objects of the two ABIs together.
FLOAT_ABI=${CAPSTONE_VIRTUAL_FLOAT_ABI:-lp64}
[[ $FLOAT_ABI == lp64 || $FLOAT_ABI == lp64d ]] || {
  echo "CAPSTONE_VIRTUAL_FLOAT_ABI is lp64 or lp64d, not '$FLOAT_ABI'" >&2; exit 2; }

# ---- 3. musl, runtime, builtins -----------------------------------------
# A private musl tree and archive. prepare-musl-capstone.sh rewrites
# arch/capstone64 in place, and the default cache is shared with other work.
export MUSL_CACHE_ROOT=$CPY_ROOT/musl-src
mkdir -p "$MUSL_CACHE_ROOT"
shared_tarball=$CAPSTONE_TMP_ROOT/musl-src/musl-1.2.5.tar.gz
[[ -f "$MUSL_CACHE_ROOT/musl-1.2.5.tar.gz" || ! -f "$shared_tarball" ]] \
  || cp "$shared_tarball" "$MUSL_CACHE_ROOT/"
MUSL_DIR=$(bash "$PORTS_DIR/musl-capstone/prepare-musl-capstone.sh" | tail -1)
log "building libc-capstone.a with $CAPSTONE_CLANG"
OUT_DIR=$CPY_ROOT/musl-build bash "$PORTS_DIR/musl-capstone/build-musl-capstone.sh" >&2
LIBC_ARCHIVE=$CPY_ROOT/musl-build/libc-capstone.a

# The application SDK is the only startup and syscall implementation.
RT=$CPY_ROOT/runtime
rm -f "$RT"/*.o
INC=(-nostdinc -isystem "$MUSL_DIR/arch/capstone64" -isystem "$MUSL_DIR/arch/generic"
     -isystem "$MUSL_DIR/obj/include" -isystem "$MUSL_DIR/include"
     -I"$MUSL_DIR/src/include" -I"$MUSL_DIR/src/internal" -I"$MUSL_DIR/obj/src/internal")
CF=(-target capstone64-unknown-elf -Xclang -target-feature -Xclang +m
    -Xclang -target-feature -Xclang +a -ffreestanding -fno-builtin -fno-jump-tables
    -ffunction-sections -fdata-sections -std=c99 -O1 -w -Wno-int-conversion
    -D_XOPEN_SOURCE=700 "${INC[@]}")
CF+=(-mllvm -capstone-gp-free -mllvm -capstone-image-gp
     -Xclang -target-feature -Xclang +f -Xclang -target-feature -Xclang +d -Xclang -target-abi -Xclang "$FLOAT_ABI")
# compiler-rt's generic builtins, as an ARCHIVE so the linker takes only what is
# referenced -- which is what a toolchain's libclang_rt.builtins.a is. The
# benchmarks' hand-picked soft-float list would make configure report a libc
# function missing whenever the function needs a builtin the list lacks.
COMPILER_RT=$REPO_ROOT/compiler-rt/lib/builtins
BF=(-target capstone64-unknown-elf -Xclang -target-feature -Xclang +m
    -ffreestanding -fno-builtin -ffunction-sections -fdata-sections -O1 -w -I"$COMPILER_RT")
BF+=(-mllvm -capstone-gp-free -mllvm -capstone-image-gp
     -Xclang -target-feature -Xclang +f -Xclang -target-feature -Xclang +d -Xclang -target-abi -Xclang "$FLOAT_ABI")
rm -f "$CPY_ROOT/builtins"/*.o "$CPY_ROOT/builtins/failed.txt"
built=0; failed=0
for f in "$COMPILER_RT"/*.c; do
  b=$(basename "$f" .c)
  if "$CAPSTONE_CLANG" "${BF[@]}" -c "$f" -o "$CPY_ROOT/builtins/$b.o" 2>"$CPY_ROOT/builtins/$b.err"; then
    built=$((built+1)); rm -f "$CPY_ROOT/builtins/$b.err"
  else
    failed=$((failed+1)); rm -f "$CPY_ROOT/builtins/$b.o"
    printf '%s\t%s\n' "$b" "$(grep -m1 'error' "$CPY_ROOT/builtins/$b.err")" >> "$CPY_ROOT/builtins/failed.txt"
  fi
done
(( built > 0 )) || { echo "no compiler-rt builtin compiled" >&2; exit 2; }
rm -f "$CPY_ROOT/libclang_rt.builtins.a"
"$LLVM_AR" rcs "$CPY_ROOT/libclang_rt.builtins.a" "$CPY_ROOT/builtins"/*.o
log "compiler-rt builtins: $built archived, $failed did not compile (builtins/failed.txt)"

# One archive for the wrapper: musl first, builtins after, as a link would order them.
COMBINED=$CPY_ROOT/libc-and-builtins.a
rm -f "$COMBINED"
printf 'CREATE %s\nADDLIB %s\nADDLIB %s\nSAVE\nEND\n' \
  "$COMBINED" "$LIBC_ARCHIVE" "$CPY_ROOT/libclang_rt.builtins.a" | "$LLVM_AR" -M

# ---- the SDK -------------------------------------------------------------
bash "$PORTS_DIR/common/application/build-sdk.sh" "$RT" "$MUSL_DIR" "$COMBINED"
export CAPSTONE_SDK=$RT
export CPY_MUSL=$MUSL_DIR CPY_RUNTIME_DIR=$RT CPY_LIBC_ARCHIVE=$COMBINED
export CPY_SUBLET=${CPY_SUBLET:-0}
CC=$RT/capstone-cc

# ---- 4. the link check must be able to say no ----------------------------
LC=$CPY_ROOT/linkcheck; rm -rf "$LC"; mkdir -p "$LC"
printf '#include <string.h>\nint main(void){return (int)strlen("x");}\n' > "$LC/has.c"
printf 'char capstone_no_such_function(void);\nint main(void){return capstone_no_such_function();}\n' > "$LC/hasnot.c"
"$CC" -O1 "$LC/has.c" -o "$LC/has.dom" >"$LC/has.log" 2>&1 \
  || { cat "$LC/has.log" >&2; echo "link check: a program calling strlen does not link" >&2; exit 2; }
if "$CC" -O1 "$LC/hasnot.c" -o "$LC/hasnot.dom" >"$LC/hasnot.log" 2>&1; then
  echo "link check: an undefined function LINKED; configure's HAVE_* would all be yes" >&2; exit 2
fi
grep -q 'undefined symbol: capstone_no_such_function' "$LC/hasnot.log" \
  || { cat "$LC/hasnot.log" >&2; echo "link check: failed, but not for the undefined symbol" >&2; exit 2; }
if "$CC" -O1 "$LC/has.c" -lz -o "$LC/hasz.dom" >"$LC/hasz.log" 2>&1; then
  echo "link check: -lz accepted; configure would find a zlib this target does not have" >&2; exit 2
fi
log "link check: strlen links, an undefined function and -lz are refused"

# ---- 4b. zlib, cross-built for the target --------------------------------
# The port used to have no zlib, so configure left _zlib out. zlib is plain C
# that cross-compiles for capstone64 unchanged, and the allocator-boundary
# corpus's gh-148395 decompressor case needs _zlib to run in the interpreter.
# Built here as a static archive and handed to configure by -I/-L: the link
# check above still proves the BASE SDK refuses a bare -lz, so nothing but this
# explicit archive can satisfy it.
ZLIB_VERSION=1.3.1
ZLIB_SHA256=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha256"])' "$SCRIPT_DIR/toolchain/zlib-upstream.json")
ZLIB_URL=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["url"])' "$SCRIPT_DIR/toolchain/zlib-upstream.json")
ZLIB_ARCHIVE=${CPY_ZLIB_ARCHIVE:-$CPY_ROOT/download/zlib-$ZLIB_VERSION.tar.gz}
ZDIR=$CPY_ROOT/zlib
[[ -f "$ZLIB_ARCHIVE" ]] || curl -fL "$ZLIB_URL" -o "$ZLIB_ARCHIVE"
zgot=$(sha256sum "$ZLIB_ARCHIVE" | cut -d' ' -f1)
[[ "$zgot" == "$ZLIB_SHA256" ]] || { echo "zlib archive SHA-256 mismatch: $zgot" >&2; exit 2; }
rm -rf "$ZDIR"; mkdir -p "$ZDIR"
tar -xzf "$ZLIB_ARCHIVE" -C "$ZDIR"
ZSRC=$ZDIR/zlib-$ZLIB_VERSION
# No ./configure: the shipped zconf.h fits a static build. Z_HAVE_UNISTD_H is
# the only knob musl needs. The object set is zlib's own Makefile.in OBJZ+OBJG.
ZOBJS=""
for zc in adler32 crc32 deflate infback inffast inflate inftrees trees zutil \
          compress uncompr gzclose gzlib gzread gzwrite; do
  "$CC" -O1 -DZ_HAVE_UNISTD_H -I"$ZSRC" -c "$ZSRC/$zc.c" -o "$ZDIR/$zc.o" 2>"$ZDIR/$zc.err" \
    || { cat "$ZDIR/$zc.err" >&2; echo "zlib: $zc.c did not cross-compile" >&2; exit 2; }
  ZOBJS="$ZOBJS $ZDIR/$zc.o"
done
# shellcheck disable=SC2086
"$LLVM_AR" rcs "$ZDIR/libz.a" $ZOBJS
cp "$ZSRC/zlib.h" "$ZSRC/zconf.h" "$ZDIR/"
# -lz now resolves, but only with this -L: prove it, so a silently-empty archive
# cannot pass as a working zlib later.
"$CC" -O1 -I"$ZDIR" -L"$ZDIR" "$LC/has.c" -lz -o "$ZDIR/haslz.dom" >"$ZDIR/haslz.log" 2>&1 \
  || { cat "$ZDIR/haslz.log" >&2; echo "zlib: -lz does not resolve against the cross-built libz.a" >&2; exit 2; }
log "zlib $ZLIB_VERSION cross-built: $ZDIR/libz.a, header in $ZDIR"

# ---- 5. configure -------------------------------------------------------
rm -rf "$BUILD_DIR"; mkdir -p "$BUILD_DIR"
# Answers configure cannot get by running a program on the target. Each is a
# fact about the domain, not a way to make configure pass.
cat > "$BUILD_DIR/config.site" <<'EOF'
# /dev/ptmx: configure would probe the BUILD host's /dev, which says nothing
# about the guest. The answer is not used: HAVE_OPENPTY is 1 and os.openpty
# goes through musl's openpty, which opens /dev/ptmx itself.
ac_cv_file__dev_ptmx=no
ac_cv_file__dev_ptc=no
# getaddrinfo is never run (no socket opcode); "not buggy" only stops configure
# from refusing to continue without a run test.
ac_cv_buggy_getaddrinfo=no
# mmap links (musl defines it) but the hostcall does not serve it. With
# HAVE_MMAP obmalloc maps its arenas directly (_PyMem_ArenaAlloc, 3 calls at
# startup measured natively), and every one would fail; without it obmalloc
# takes them from malloc. The mmap module goes with it, which a domain cannot
# use anyway.
ac_cv_func_mmap=no
# Left to itself this check CRASHES the compiler (C-51: its conftest uses
# _Py_atomic_or_uint8), configure reads the crash as "libatomic needed", and
# LIBS gains a -latomic no capstone64 library provides. With +a every width the
# check uses is lowered inline, so the answer is no.
ac_cv_libatomic_needed=no
# Process pools and POSIX shared memory: a domain is one hart and cannot fork,
# and _multiprocessing does not compile here anyway -- multiprocessing.h stops
# with #error because its HANDLE is an integer as wide as a pointer, and none is.
py_cv_module__multiprocessing=n/a
py_cv_module__posixshmem=n/a
EOF
log "configuring CPython for riscv64-unknown-linux-musl via $CC"
# 0014 includes <capstone/capability.h> for CDERIVE and CREVOKE.
SUBLET_CPPFLAGS=
[[ ${CPY_SUBLET:-0} != 1 ]] || SUBLET_CPPFLAGS="-I$REPO_ROOT/capstone/runtime/include"
# --without-computed-gotos: a table of &&label values is emitted WITHOUT
#   capability-init records and loads untagged; the first dispatch faults on
#   instruction fetch. It compiles cleanly, so a compile survey cannot see it.
#   docs/history/05-08-2026_06-00-00_gp-captable-lua-bringup.md, "KNOWN COMPILER GAP".
# MODULE_BUILDTYPE=static: no dlopen in a domain, so every module is built in.
# --with-pkg-config=no: the host's pkg-config would hand over host library flags.
# RANLIB is `llvm-ar s`: not every LLVM build here has the llvm-ranlib link.
# -D_Py_FORK_EXEC_POSIX_SPAWN: no fork in a domain; patches/...-0015 routes
#   _posixsubprocess.fork_exec through posix_spawn, which the launcher serves.
#   It does not make fork without exec possible.
# Thread-locals are C11 thread-locals: with threads (C-47 fixed) patch 0006 and
#   -D_Py_THREAD_LOCAL_AS_GLOBAL are gone, and the check below refuses them.
# -I$ZDIR/-L$ZDIR let configure find zlib.h and resolve -lz to the cross-built
#   libz.a; without -L a bare -lz still fails (the link check above), so this is
#   the only zlib the build can see. CONFIGURE_CPPFLAGS/LDFLAGS carry both into
#   the Makefile, so zlibmodule.c compiles and the module link finds libz.a.
(cd "$BUILD_DIR" && \
  CONFIG_SITE="$BUILD_DIR/config.site" MODULE_BUILDTYPE=static \
  CPPFLAGS="-D_Py_FORK_EXEC_POSIX_SPAWN -I$ZDIR ${SUBLET_CPPFLAGS:-}" \
  LDFLAGS="-L$ZDIR" \
  CC="$CC" AR="$LLVM_AR" RANLIB="$LLVM_AR s" READELF=: \
  "$CPY_SRC/configure" \
    --host=riscv64-unknown-linux-musl \
    --build="$("$CPY_SRC/config.guess")" \
    --with-build-python="$BUILD_PYTHON" \
    --disable-shared --disable-ipv6 --disable-test-modules \
    --without-ensurepip --without-computed-gotos \
    --with-pkg-config=no \
    > configure.log 2>&1) \
  || { tail -30 "$BUILD_DIR/configure.log" >&2; echo "configure failed: $BUILD_DIR/configure.log" >&2; exit 2; }
[[ -s "$BUILD_DIR/pyconfig.h" && -s "$BUILD_DIR/Makefile" ]] \
  || { echo "configure produced no pyconfig.h/Makefile" >&2; exit 2; }
# The settings above reach configure only through its environment and argv;
# a slip in how they are passed leaves configure running with its defaults and
# nothing failing. Read them back from what configure wrote.
# MODULE_BUILDTYPE is substituted into Modules/Setup.stdlib, not the Makefile:
# its first build-type marker must be *static*. (The later *shared* block holds
# only test modules, which --disable-test-modules leaves commented out.)
[[ "$(grep -m1 -E '^\*(static|shared)\*$' "$BUILD_DIR/Modules/Setup.stdlib")" == '*static*' ]] \
  || { echo "configure did not take MODULE_BUILDTYPE=static" >&2; exit 2; }
if grep -qE '^[a-z_]' <(sed -n '/^\*shared\*$/,$p' "$BUILD_DIR/Modules/Setup.stdlib"); then
  echo "Setup.stdlib builds a module as shared; a domain cannot load it" >&2; exit 2
fi
grep -q "loading site script $BUILD_DIR/config.site" "$BUILD_DIR/configure.log" \
  || { echo "configure did not read $BUILD_DIR/config.site" >&2; exit 2; }
grep -qE '^CONFIGURE_CPPFLAGS=.*-D_Py_FORK_EXEC_POSIX_SPAWN' "$BUILD_DIR/Makefile" \
  || { echo "configure did not enable patch 0015 (posix_spawn)" >&2; exit 2; }
# zlib must have been found: the whole point of the cross-build above is _zlib,
# and a silent miss would leave the module out exactly as before.
grep -q '^MODULE_ZLIB_STATE=yes' "$BUILD_DIR/Makefile" \
  || { echo "configure did not find the cross-built zlib (MODULE_ZLIB_STATE not yes)" >&2; exit 2; }
if grep -qE '^CONFIGURE_CPPFLAGS=.*-D_Py_THREAD_LOCAL_AS_GLOBAL' "$BUILD_DIR/Makefile"; then
  echo "threading requires real thread-locals" >&2; exit 2
fi
# A configure check whose conftest crashes the compiler reads as "feature
# absent", silently. Every such check must be one whose answer is right anyway.
python3 - "$BUILD_DIR/config.log" <<'PY' || exit 2
import re, sys
EXPECTED = {
    # x86 and m68k FPU control words: foreign to this target, "no" is correct.
    # The crash itself is C-53 (an inline-asm "m" input operand).
    "whether we can use gcc inline assembler to get and set x87 control word",
    "whether we can use gcc inline assembler to get and set mc68881 fpcr",
}
check, crashed = None, set()
for line in open(sys.argv[1], errors="replace"):
    m = re.match(r"configure:\d+: checking (.*)", line)
    if m:
        check = m.group(1).strip()
    elif re.search(r"PLEASE submit a bug report|Assertion `.*' failed|error in backend|exit code 139", line):
        crashed.add(check)
if not crashed <= EXPECTED:
    print("configure checks that crashed the compiler, answer unreviewed:", file=sys.stderr)
    for c in sorted(crashed - EXPECTED):
        print("  " + c, file=sys.stderr)
    sys.exit(2)
print(f"[prepare] configure checks that crashed the compiler: {len(crashed)}, all reviewed", file=sys.stderr)
PY
for m in _MULTIPROCESSING _POSIXSHMEM; do
  grep -q "^MODULE_${m}_STATE=n/a" "$BUILD_DIR/Makefile" \
    || { echo "configure did not take py_cv_module_${m,,}=n/a from config.site" >&2; exit 2; }
done
if grep -q '^#define HAVE_MMAP 1' "$BUILD_DIR/pyconfig.h"; then
  echo "configure found mmap; obmalloc would map arenas through an unserved syscall" >&2; exit 2
fi
if grep -qE '^LIBS=.*-latomic' "$BUILD_DIR/Makefile"; then
  echo "configure put -latomic in LIBS; no capstone64 libatomic exists" >&2; exit 2
fi
if grep -q '^#define USE_COMPUTED_GOTOS 1' "$BUILD_DIR/pyconfig.h"; then
  echo "configure enabled computed gotos" >&2; exit 2
fi

# CPY_TEST_CAPI=1 builds in _testinternalcapi and _testlimitedcapi, which some
# of the allocator-boundary corpus's upstream reproducers import (cases 15 and
# 23 die at import without them). --disable-test-modules puts every test module
# in Setup.stdlib's *shared* block, which a static image cannot load, so these
# two go into Setup.local's *static* block instead.
if [[ ${CPY_TEST_CAPI:-0} == 1 ]]; then
  limited="_testlimitedcapi _testlimitedcapi.c"
  for f in abstract bytearray bytes complex dict eval float heaptype_relative import \
           list long object pyos set sys tuple unicode vectorcall_limited file; do
    limited+=" _testlimitedcapi/$f.c"
  done
  # _capstone_nomemory is the pyfailmalloc hook (CPython's _testcapi.set_nomemory),
  # copied verbatim into its own module (toolchain/capstone-nomemory.c) because the
  # full _testcapi is 32 files the domain does not need. gh-148395's decompressor
  # case uses it to force the MemoryError its defect lives on. Staged into the
  # source Modules dir so makesetup resolves it like any module source.
  cp "$SCRIPT_DIR/toolchain/capstone-nomemory.c" "$CPY_SRC/Modules/capstone-nomemory.c"
  printf '\n*static*\n%s\n%s\n%s\n' \
    "_testinternalcapi _testinternalcapi.c _testinternalcapi/test_lock.c _testinternalcapi/pytime.c _testinternalcapi/set.c _testinternalcapi/test_critical_sections.c" \
    "$limited" \
    "_capstone_nomemory capstone-nomemory.c" >> "$BUILD_DIR/Modules/Setup.local"
  (cd "$BUILD_DIR" && make Makefile > make-makefile.log 2>&1) \
    || { tail -12 "$BUILD_DIR/make-makefile.log" >&2; echo "make Makefile failed" >&2; exit 2; }
  for m in _testinternalcapi _testlimitedcapi _capstone_nomemory; do
    grep -q "$m" "$BUILD_DIR/Makefile" \
      || { echo "CPY_TEST_CAPI=1 but $m is not in the Makefile" >&2; exit 2; }
  done
  log "test C-API modules built in: _testinternalcapi, _testlimitedcapi, _capstone_nomemory"
fi

# sysconfig's build-time variables, the module the interpreter imports as
# _sysconfigdata__linux_. The survey and link never run the make target that
# writes it, and without it `import sysconfig` -- and test.support, and every
# upstream reproducer that uses either -- stops with ModuleNotFoundError. The
# native build Python writes it from this tree's Makefile, so the values are
# the target's.
(cd "$BUILD_DIR" && make pybuilddir.txt > pybuilddir.log 2>&1) \
  || { tail -12 "$BUILD_DIR/pybuilddir.log" >&2; echo "make pybuilddir.txt failed" >&2; exit 2; }
[[ -f "$BUILD_DIR/$(cat "$BUILD_DIR/pybuilddir.txt")/_sysconfigdata__linux_.py" ]] \
  || { echo "no _sysconfigdata__linux_.py under $(cat "$BUILD_DIR/pybuilddir.txt")" >&2; exit 2; }

# The environment the survey needs to drive make with the same wrapper.
cat > "$BUILD_DIR/capstone-env.sh" <<EOF
export CAPSTONE_CLANG='$CAPSTONE_CLANG' CAPSTONE_LD_LLD='$CAPSTONE_LD_LLD'
export CPY_MUSL='$MUSL_DIR' CPY_RUNTIME_DIR='$RT' CPY_LIBC_ARCHIVE='$COMBINED'
export CAPSTONE_SDK='$RT' CPY_SUBLET='$CPY_SUBLET'
EOF
printf '%s\n' "${APPLIED[@]}" > "$BUILD_DIR/applied-patches.txt"
printf '%s\n' "$BUILD_DIR"
