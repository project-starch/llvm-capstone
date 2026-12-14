#!/usr/bin/env bash
# build-pg-lpf.sh (nested lane, 2026-12-14): build-pg-t3.sh on the Optimized footing: t3lpf/env.sh (the LPF SDK and flags)
# for CC and FULLF, and the lp64d runtime headers (c4/wt-lp64d, equal to wt-trap's) for the shim; and CF's target ABI is lp64d,
# because CF compiles static_modules.o (the modules' symbol table) directly and the LPF SDK's link refuses an lp64 object
# (first run: 'built for another floating-point calling convention'). CF compiles nothing else here. Its header follows.
# build-pg-t3.sh (nested lane, 2026-11-30): Table 3's PostgreSQL on B5b-2's trap route. A copy of the lane's
# nested/pg/build-domain-native.sh (image set 10's recipe, header below) with three changes, nothing else:
#  - the SDK is the trap-route application SDK (b5b2/env.sh $CC: c4/b5b2spec/sdk-trap, the same llvm-c9 clang) and
#    the codegen flags are the Full arm's (env.sh $FULLF), as every other Table 3 image;
#  - the protected arm compiles against the trap tree's runtime headers (b5b2/wt-trap) and force-includes
#    ports/oneop-shim.h, because 0003 calls the two-operand capstone_cap_revoke_child, illegal on B5b-2;
#  - nothing else: the harness patch and shims, the Q-15 0003 and the settings are set 10's (build-pg-t3-run.sh).
# --- the native recipe's header follows ---
# PostgreSQL 17.5's backend as a Capstone musl domain: musl and the port runtime
# from a given llvm-capstone tree, the backend configured and compiled with the
# port's patches and settings, and one link. The output is $PG_SU_ROOT/link/postgres.dom
# and link/undefined.txt, the symbols the link could not resolve (empty on a full link).
#
#   RUNTIME_REPO=<llvm-capstone tree whose musl-capstone runtime to use> \
#     bash build-domain.sh [<postgresql-17.5.tar.bz2>]
#
# RUNTIME_REPO defaults to this tree. The runtime rows of the plan live on the
# runtime/* branches until they are in dev, so a build that needs them names a
# worktree of the newest one. Needs CAPSTONE_LLVM_BUILD_DIR (clang, ld.lld).
#
# Settings, and why (plan: docs/plans/postgres-single-user-port.md, layer 2):
#   CFLAGS -O1, no -g            Common release setting for the CheriBSD pair;
#                                  Assignment Tracking (C-50) runs only with debug info
#   -DWAIT_USE_POLL              the latch on poll + a self-pipe, not epoll + signalfd
#   pgac_cv_computed_goto=no     a table of &&labels loads untagged (the Lua/CPython trap)
#   MAXIMUM_ALIGNOF 16           configure derives it from long/double, not pointers;
#                                every palloc and tuple would put capabilities on 8-byte slots
#   patches/0001                 the executor's ExprEvalStep guard, for 16-byte pointers
#   patches/0002                 aset's smallest chunk holds a capability (the mmgr port's)
#   level0 arena                 PGSU_ARENA_BYTES, default 64 MiB: the backend's shared
#                                memory (mmap, shm) and its own heap both come from it
set -euo pipefail
SCRIPT_DIR=<hdd>/capstone/wt-nested/capstone/ports/postgres/app
source "$SCRIPT_DIR/../../../tests/capstone-test-env.sh" >/dev/null
ROOT=${PG_SU_ROOT:-$CAPSTONE_TMP_ROOT/pg-single-user}
RT=${RUNTIME_REPO:-$CAPSTONE_REPO_ROOT}
NESTED=${PGSU_NESTED:-none}
case "$NESTED" in none|sublet) ;; *) echo "PGSU_NESTED=$NESTED?" >&2; exit 2 ;; esac
# The spatial observer patches mcxt.c, which patch 0003 rewrites the dispatch of.
[[ $NESTED == none || ${PGSU_GAP_OBSERVER:-0} == 0 ]] \
  || { echo "PGSU_GAP_OBSERVER is the unprotected arm's instrument" >&2; exit 2; }
MANAGER=$SCRIPT_DIR/../memory-contexts
MUSL_PORT=$RT/capstone/ports/musl-capstone
MRT=$MUSL_PORT/runtime
TARBALL=${1:-$CAPSTONE_TMP_ROOT/pg-mmgr-host/pg.tar.bz2}
ARENA=${PGSU_ARENA_BYTES:-$((64 * 1024 * 1024))}
JOBS=${JOBS:-16}
OPT=${PGSU_OPT_LEVEL:--O1}
case "$OPT" in -O0|-O1|-O2) ;; *) echo "PGSU_OPT_LEVEL=$OPT?" >&2; exit 2;; esac
# PGSU_FROM=runtime|configure|make|link starts at that stage and keeps what the
# earlier ones made: "make" after a patch, "link" after a runtime change (the
# runtime is rebuilt by "runtime", which does not reconfigure).
FROM=${PGSU_FROM:-all}
[[ -f "$TARBALL" ]] || { echo "no tarball $TARBALL" >&2; exit 2; }
[[ $(sha256sum "$TARBALL" | cut -d' ' -f1) == fcb7ab38e23b264d1902cb25e6adafb4525a6ebcbd015434aeef9eda80f528d8 ]] \
  || { echo "not the pinned PostgreSQL 17.5 archive: $TARBALL" >&2; exit 2; }
[[ -f "$MRT/hostcall.c" ]] || { echo "no runtime at $MRT (RUNTIME_REPO=$RT)" >&2; exit 2; }
mkdir -p "$ROOT/runtime" "$ROOT/link" "$ROOT/domain"
log() { echo "[build-domain] $*"; }
# PGSU_ONLY="runtime link" runs just the stages named (a runtime change needs
# no reconfigure: the compiler's objects do not depend on the runtime's).
stage() {
  [[ -z ${PGSU_ONLY:-} ]] || { [[ " $PGSU_ONLY " == *" $1 "* ]]; return; }
  case "$FROM" in all) return 0;; runtime) [[ $1 != musl ]];; configure) [[ $1 == configure || $1 == make || $1 == link ]];; make) [[ $1 == make || $1 == link ]];; link) [[ $1 == link ]];; *) echo "PGSU_FROM=$FROM?" >&2; exit 2;; esac
}

# ---- musl and its archive, private to this build --------------------------
export MUSL_CACHE_ROOT=$ROOT/musl-src
mkdir -p "$MUSL_CACHE_ROOT"
[[ -f "$MUSL_CACHE_ROOT/musl-1.2.5.tar.gz" || ! -f "$CAPSTONE_TMP_ROOT/musl-src/musl-1.2.5.tar.gz" ]] \
  || cp "$CAPSTONE_TMP_ROOT/musl-src/musl-1.2.5.tar.gz" "$MUSL_CACHE_ROOT/"
MUSL=$(bash "$MUSL_PORT/prepare-musl-capstone.sh" | tail -1)
if stage musl; then
  OUT_DIR=$ROOT/musl-build bash "$MUSL_PORT/build-musl-capstone.sh" >/dev/null
fi
ARCHIVE=$ROOT/musl-build/libc-capstone.a
[[ -f "$ARCHIVE" ]] || { echo "no $ARCHIVE" >&2; exit 2; }
log "musl $MUSL, archive $ARCHIVE"

# ---- the runtime: the shared application SDK --------------------------------
INC=(-nostdinc -isystem "$MUSL/arch/capstone64" -isystem "$MUSL/arch/generic"
     -isystem "$MUSL/obj/include" -isystem "$MUSL/include")
CF=(-target capstone64-unknown-elf -Xclang -target-feature -Xclang +m
    -Xclang -target-feature -Xclang +a -ffreestanding -fno-builtin -fno-jump-tables
    -ffunction-sections -fdata-sections -O1 -w -Wno-int-conversion "${INC[@]}")
RF=("${CF[@]}" -std=c99 -D_XOPEN_SOURCE=700
    -I"$MUSL/src/include" -I"$MUSL/src/internal" -I"$MUSL/obj/src/internal")
if [[ ${CAPSTONE_APPLICATION_PROFILE:-virtual} == virtual ]]; then
  CF+=(-mllvm -capstone-gp-free -mllvm -capstone-image-gp
       -Xclang -target-feature -Xclang +f -Xclang -target-feature -Xclang +d
       -Xclang -target-abi -Xclang lp64d)
  RF+=(-mllvm -capstone-gp-free -mllvm -capstone-image-gp
       -Xclang -target-feature -Xclang +f -Xclang -target-feature -Xclang +d
       -Xclang -target-abi -Xclang lp64)
fi
O=$ROOT/runtime
if stage runtime; then
  bash "$RT/capstone/ports/common/application/build-sdk.sh" "$O" "$MUSL" "$ARCHIVE" \
    -DCAPSTONE_APPLICATION_ARENA_BYTES="$ARENA"
fi
# nested lane (build-domain-native.sh, a copy of build-domain.sh): compile and link with the FRCDKMS SDK, the SPEC
# and speedtest1 silicon images' SDK (llvm-c9; wt-ms runtime and libc; native_io; heap lifetimes ON), because the
# runtime built above is dev's, which has no native-route syscall path. The SDK built above is left unused.
O=$(dirname "$(bash -c 'source <hdd>/capstone/nested/t3lpf/env.sh; echo "$CC"')")
FRCD=$(bash -c 'source <hdd>/capstone/nested/t3lpf/env.sh; echo "$FULLF"')
export CAPSTONE_SDK=$O
export PATH=$O:$CAPSTONE_LLVM_BIN:$PATH
"$O/capstone-cc" --check-toolchain
{
  printf 'export CAPSTONE_SDK=%q\n' "$O"
  printf 'export PATH=%q:$PATH\n' "$O:$CAPSTONE_LLVM_BIN"
} > "$ROOT/capstone-env.sh"

# ---- what the objects were built with ------------------------------------------
# Make rebuilds an object when its sources change, not when the compiler, the
# SDK's profile or the flags do, so an object is reused only under the identity
# it was built with: the SDK's compiler (which the direct compilations below
# must also be), its profile and codegen, and this script's flags. The stamp is
# written after a make stage succeeds and removed before one starts.
SDK_CC=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["cc"])' "$O/sdk.json")
[[ $(realpath "$SDK_CC") == $(realpath "$CAPSTONE_CLANG") ]] \
  || { echo "CAPSTONE_CLANG $CAPSTONE_CLANG is not the SDK's compiler $SDK_CC" >&2; exit 2; }
# Configure bakes the compiler, the SDK and its CFLAGS into the Makefiles, so
# a change of any of them needs a configure, not a clean make.
CONFIG_IDENTITY=$({ sha256sum < "$(realpath "$SDK_CC")"
                    python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c.get("profile") or sys.exit(
                      "the SDK in "+sys.argv[1]+" names no profile; rebuild it (PGSU_FROM=runtime)"), c["codegen"])' "$O/sdk.json"
                    printf '%s\n' "$OPT" "$NESTED" "${PGSU_GAP_OBSERVER:-0}"; } | sha256sum | cut -d' ' -f1)
IDENTITY=$(printf '%s\n' "$CONFIG_IDENTITY" "${CF[@]}" | sha256sum | cut -d' ' -f1)
STAMP=$ROOT/domain/objects.identity
CONFIG_STAMP=$ROOT/domain/configure.identity

# ---- the source, patched -------------------------------------------------------
cd "$ROOT/domain"
MODE_FILE=$ROOT/domain/nested.mode
# Over each patch's name and contents, not the paths sha256sum would print:
# the same patch set in a second worktree is the same patch set, and hashing
# the paths made every build root look stale outside the tree that made it.
PATCH_HASH=$({ for p in "$SCRIPT_DIR"/patches/*.patch ${PG_HARNESS_PATCH:-} ${PG_NESTED_PATCH:-}; do
                 printf '%s ' "$(basename "$p")"; sha256sum < "$p"
               done; } | sha256sum | cut -d' ' -f1)
if [[ -d postgresql-17.5 && $(cat "$ROOT/domain/patchset.sha256" 2>/dev/null) != "$PATCH_HASH" ]]; then
  echo "source patch set changed; use a fresh PG_SU_ROOT" >&2; exit 2
fi
if [[ -f "$MODE_FILE" && $(cat "$MODE_FILE") != "$NESTED" ]]; then
  echo "prepared source is $(cat "$MODE_FILE"), requested $NESTED" >&2; exit 2
fi
if [[ -d postgresql-17.5 && ! -f "$MODE_FILE" && $NESTED != none ]]; then
  echo "existing source has no nested mode identity; use a fresh PG_SU_ROOT" >&2; exit 2
fi
if [[ ! -d postgresql-17.5 ]]; then
  tar xjf "$TARBALL"
  for p in "$SCRIPT_DIR"/patches/*.patch; do
    # The spatial observer's hooks sit where patch 0003 changes mcxt.c.
    [[ $NESTED == sublet && $p == */0017-* ]] && continue
    (cd postgresql-17.5 && patch -p1 -s < "$p") || { echo "patch $p did not apply" >&2; exit 2; }
    log "applied $(basename "$p")"
  done
  if [[ $NESTED == sublet ]]; then
    # The 17.0 and 17.5 manager sources are identical; the replay's patch serves both.
    p=$MANAGER/patches/postgresql-17.0-0003-memory-contexts-sublet-lifetimes.patch
    # nested lane: PG_NESTED_PATCH overrides it (the Q-15 placement repair, lane q15-placement 57215acb2dbb).
    [[ -n ${PG_NESTED_PATCH:-} ]] && p=$PG_NESTED_PATCH
    (cd postgresql-17.5 && patch --batch --forward --fuzz=0 -p1 -s < "$p") \
      || { echo "nested patch $p did not apply" >&2; exit 2; }
    log "applied $(basename "$p") to PostgreSQL 17.5"
  fi
  # nested lane: a harness-only patch, the same in both arms (PG_HARNESS_PATCH, e.g. the run-as-root one).
  if [[ -n ${PG_HARNESS_PATCH:-} ]]; then
    (cd postgresql-17.5 && patch --batch --forward --fuzz=0 -p1 -s < "$PG_HARNESS_PATCH") \
      || { echo "harness patch $PG_HARNESS_PATCH did not apply" >&2; exit 2; }
    log "applied harness $(basename "$PG_HARNESS_PATCH")"
  fi
fi
# The corpus's own module, copied in rather than kept in the tarball: cases 05
# and 06 are reached by a C caller because no SQL statement can reach them, and
# a module is how a C caller gets to run inside the backend. Copied on every
# run so an edit to it rebuilds, and harmless on a reused root.
mkdir -p postgresql-17.5/contrib/pgcorpus_reach
cp "$SCRIPT_DIR"/reach-module/* postgresql-17.5/contrib/pgcorpus_reach/

printf '%s\n' "$NESTED" > "$MODE_FILE"
printf '%s\n' "$PATCH_HASH" > "$ROOT/domain/patchset.sha256"
cd postgresql-17.5

# Every object this build makes, the modules' and the link's included: make
# clean misses the copied-in module, and distclean the configured ones.
remove_objects() {
  rm -f "$STAMP"
  find src contrib -name '*.o' -delete
  find src -name objfiles.txt -delete
  rm -f "$ROOT"/link/*.o
}

# ---- configure, with the answers this target needs forced -------------------------
if stage configure; then
  remove_objects
  rm -f "$CONFIG_STAMP"
  [[ -f config.status ]] && make distclean >/dev/null 2>&1 || true
  nested_flags=
  if [[ $NESTED == sublet ]]; then
    nested_flags="-I<hdd>/capstone/c4/wt-lp64d/capstone/runtime/include${PG_NESTED_INC:+ -I$PG_NESTED_INC} -include <hdd>/capstone/nested/b5b2/ports/oneop-shim.h"
  elif [[ ${PGSU_GAP_OBSERVER:-0} == 1 ]]; then
    nested_flags="-DPG_SPATIAL_GAP_OBSERVER=1 -I$SCRIPT_DIR/toolchain"
  fi
  CC=capstone-cc CFLAGS="$OPT -DWAIT_USE_POLL $nested_flags $FRCD" pgac_cv_computed_goto=no \
    ./configure --host=riscv64-unknown-linux-musl --enable-depend \
      --without-readline --without-zlib --without-icu --with-system-tzdata=/usr/share/zoneinfo \
      > "$ROOT/domain-configure.log" 2>&1 \
    || { tail -5 "$ROOT/domain-configure.log" >&2; echo "configure failed" >&2; exit 2; }
  grep -q '^#define MAXIMUM_ALIGNOF 8$' src/include/pg_config.h \
    || { echo "pg_config.h: MAXIMUM_ALIGNOF is not the 8 this forces to 16; read it" >&2; exit 2; }
  sed -i 's/^#define MAXIMUM_ALIGNOF 8$/#define MAXIMUM_ALIGNOF 16 \/* capstone: a capability, not long\/double, sets it *\//' src/include/pg_config.h
  grep -q 'define HAVE_COMPUTED_GOTO' src/include/pg_config.h \
    && { echo "pg_config.h still defines HAVE_COMPUTED_GOTO" >&2; exit 2; }
  grep -E '^#define (MAXIMUM_ALIGNOF|SIZEOF_VOID_P|USE_SYSV_SHARED_MEMORY)' src/include/pg_config.h | sed 's/^/[build-domain] /'
  printf '%s\n' "$CONFIG_IDENTITY" > "$CONFIG_STAMP"
fi
# A make or link that reuses this configuration needs the one it was made with.
if ! stage configure && { stage make || stage link; }; then
  [[ -f $CONFIG_STAMP && $(cat "$CONFIG_STAMP") == "$CONFIG_IDENTITY" ]] || {
    echo "the tree was configured with another compiler, SDK profile or CFLAGS (or none recorded);" \
         "rerun with PGSU_FROM=configure" >&2; exit 2; }
fi

# The modules linked into the image, because a domain cannot dlopen (patch 0015,
# toolchain/static_modules.c): name:directory, the directory relative to the
# source root. The first two are what initdb's setup SQL needs. The contrib
# three carry defects this corpus measures and declare no SHLIB_LINK, so they
# cross-compile with the backend's own settings and need nothing new.
#
# pgcrypto is deliberately not here. Its 17.5 OBJS list openssl.o and
# pgp-mpi-openssl.o unconditionally and its Makefile adds -lcrypto, and no
# OpenSSL is cross-built for capstone64, so the module cannot link into a
# domain image. Its case is measured on the CheriBSD arm only.
MODULES="dict_snowball:src/backend/snowball plpgsql:src/pl/plpgsql/src"
MODULES="$MODULES ltree:contrib/ltree pg_trgm:contrib/pg_trgm"
MODULES="$MODULES fuzzystrmatch:contrib/fuzzystrmatch"
MODULES="$MODULES pgcorpus_reach:contrib/pgcorpus_reach"
module_objs() { make -s -C "$1" -f Makefile -f "$SCRIPT_DIR/toolchain/print-objs.mk" print-objs; }

# ---- make ---------------------------------------------------------------------------
# Objects from an earlier run are reused only under the identity they were built with.
# Configure, or make with PGSU_CLEAN=1, starts them over instead.
fresh=0
if stage configure || { [[ ${PGSU_CLEAN:-0} == 1 ]] && stage make; }; then fresh=1; fi
if (( ! fresh )); then
  if [[ -n $(find src contrib -name '*.o' -print -quit) || -n $(find "$ROOT/link" -name '*.o' -print -quit) ]]; then
    [[ -f $STAMP ]] || { echo "objects without a build identity ($STAMP); rerun from PGSU_FROM=configure" >&2; exit 2; }
    [[ $(cat "$STAMP") == "$IDENTITY" ]] || {
      echo "objects were built with other direct-compilation flags; rerun with PGSU_FROM=configure" \
           "or PGSU_CLEAN=1 PGSU_FROM=make" >&2; exit 2; }
  fi
fi

if stage make; then
  # --enable-depend tracks headers from now on; a tree configured without it
  # (before 2026-09-24 20:30) rebuilds nothing for a patched header. PGSU_CLEAN=1
  # starts the objects over once.
  if [[ "${PGSU_CLEAN:-0}" == 1 ]]; then
    # src/include too: its header-stamp would otherwise say the generated
    # headers (errcodes.h, fmgroids.h) are current after their files are gone.
    for d in src/port src/common src/backend src/timezone src/include; do make -C "$d" clean > /dev/null 2>&1 || true; done
    remove_objects
    log "objects removed (PGSU_CLEAN=1)"
  fi
  rm -f "$STAMP"
  make -C src/backend generated-headers > "$ROOT/domain-genheaders.log" 2>&1
  export CAPSTONE_COMPILE_LOG=$ROOT/domain-objects.tsv
  : > "$CAPSTONE_COMPILE_LOG"
  make -j"$JOBS" -C src/port libpgport_srv.a > "$ROOT/domain-port.log" 2>&1
  make -j"$JOBS" -C src/common libpgcommon_srv.a > "$ROOT/domain-common.log" 2>&1
  make -k -j"$JOBS" -C src/backend > "$ROOT/domain-make.log" 2>&1 || true
  # The two bison parsers crash the compiler at -O2 (C-52's shape); at -O0 they compile.
  for f in parser/gram utils/adt/jsonpath_gram; do
    if [[ ! -f src/backend/$f.o ]]; then
      log "$f.o: retrying at -O0"
      make -C "src/backend/$(dirname "$f")" "$(basename "$f").o" CFLAGS="-O0 -DWAIT_USE_POLL" > /dev/null 2>&1 || true
    fi
  done
  # A directory whose make stopped on an error has no objfiles.txt, and the
  # retried objects alone do not write one; a second pass over the finished
  # objects does (without it, utils/adt's 20 symbols were undefined at the link).
  make -k -j"$JOBS" -C src/backend >> "$ROOT/domain-make.log" 2>&1 || true
  # The upstream top-level make also links postgres before our module table
  # and nested backend are attached, so its status is not a compile gate.
  # All 69 objfiles lists of the pinned 17.5 backend must exist instead.
  listings=$(find src/backend -name objfiles.txt | wc -l)
  [[ $listings -eq 69 ]] \
    || { echo "backend build incomplete: $listings/69 object lists" >&2; exit 2; }
  # The loadable modules (patch 0015), their objects only: a module's own link would
  # be a shared library. Pg_magic_func and _PG_init are renamed per module, so two
  # modules can be linked into one image.
  for md in $MODULES; do
    m=${md%%:*} d=${md#*:}
    # shellcheck disable=SC2046
    # CFLAGS_SL= drops the -fPIC -fvisibility=hidden a contrib MODULE_big adds
    # for a shared library. Hidden symbols are local, and the table below is
    # built from the global ones, so with it left in place a module links into
    # the image with nothing dfmgr can resolve.
    make -k -j"$JOBS" -C "$d" CFLAGS_SL= COPT="-DPg_magic_func=${m}_Pg_magic_func -D_PG_init=${m}__PG_init" \
      $(module_objs "$d") >> "$ROOT/domain-modules.log" 2>&1 || true
  done
  # CREATE EXTENSION reads <name>.control and the version scripts from the share
  # directory and fails there, before it ever asks dfmgr for the library, so the
  # objects alone are not enough: a run whose share directory lacks these files
  # records a silent arm for a statement that never executed. Staged here, and
  # the runner copies this tree into the guest's share directory.
  EXTDIR=$ROOT/share/extension
  rm -rf "$EXTDIR"; mkdir -p "$EXTDIR"
  for md in $MODULES; do
    d=${md#*:}
    case $d in contrib/*) ;; *) continue ;; esac
    m=${md%%:*}
    [[ -f $d/$m.control ]] || { echo "module $m: no $d/$m.control" >&2; exit 2; }
    cp "$d/$m.control" "$EXTDIR/"
    cp "$d"/"$m"--*.sql "$EXTDIR/"
  done
  log "extension files staged in $EXTDIR: $(find "$EXTDIR" -type f | wc -l)"
  # The survey log names an object as make named it, relative to its own directory;
  # what counts is whether the backend's link inputs exist, so look there.
  missing=$(find src/backend src/timezone -name objfiles.txt -exec cat {} + | tr ' ' '\n' | grep -v '^$' | while read -r o; do [[ -f $o ]] || echo "$o"; done)
  [[ -z $missing ]] \
    || { echo "backend build incomplete: missing objects $missing" >&2; exit 2; }
  log "objects compiled: $(find src/backend -name '*.o' | wc -l); link inputs missing: ${missing:-none}"
  if [[ ${PGSU_GAP_OBSERVER:-0} == 1 ]]; then
    "$CAPSTONE_CLANG" "${CF[@]}" -I"$SCRIPT_DIR/toolchain" \
      -I"$SCRIPT_DIR/../../../experiments/study" \
      -c "$SCRIPT_DIR/toolchain/spatial-reuse-gap.c" \
      -o "$ROOT/link/spatial-reuse-gap.o"
    log "original-layout context observer: $ROOT/link/spatial-reuse-gap.o"
  fi
  printf '%s\n' "$IDENTITY" > "$STAMP"
fi

# ---- link ---------------------------------------------------------------------------
# What the backend's own link takes: every subdirectory's objfiles.txt (paths from the
# source root), then the two server archives; the port runtime and musl are here.
# LC_ALL=C on every sort -u here. Under en_US.UTF-8 the uutils sort that
# Ubuntu 26.04 ships (0.8.0) compares contrib/ltree/_ltree_gist.o and
# contrib/ltree/ltree_gist.o -- and the symbols _ltree_compress and
# ltree_compress -- as equal, and -u silently drops one (GNU sort 9.4 keeps
# both). Found 2026-10-10: the relink on such a host lacked ltree_gist.o and
# ltree_op.o. Byte order is what a list of paths and symbols means anyway.
objs=$(find src/backend src/timezone -name objfiles.txt -exec cat {} + | tr ' ' '\n' | grep -v '^$' | LC_ALL=C sort -u)
[[ -n "$objs" ]] || { echo "no objfiles.txt under src/backend; make did not get far" >&2; exit 2; }
# The modules, and the table toolchain/static_modules.c resolves them from: every
# global function each one defines, under the name dlsym would be asked for.
NM=$(dirname "$CAPSTONE_CLANG")/llvm-nm
TABLE=$ROOT/link/static_modules_table.h
: > "$TABLE"
for md in $MODULES; do
  m=${md%%:*} d=${md#*:}
  mo=$(module_objs "$d" | tr ' ' '\n' | grep -v '^$' | sed "s|^|$d/|")
  for o in $mo; do [[ -f $o ]] || { echo "module $m: $o was not built (domain-modules.log)" >&2; exit 2; }; done
  echo "PGSU_MODULE($m)" >> "$TABLE"
  # shellcheck disable=SC2086
  "$NM" --defined-only -g $mo | awk '$2 == "T" { print $3 }' | LC_ALL=C sort -u | while read -r sym; do
    case $sym in ${m}_Pg_magic_func) n=Pg_magic_func ;; ${m}__PG_init) n=_PG_init ;; *) n=$sym ;; esac
    echo "PGSU_SYMBOL($m, \"$n\", $sym)"
  done >> "$TABLE"
  echo "PGSU_MODULE_END" >> "$TABLE"
  grep -q "PGSU_SYMBOL($m, \"Pg_magic_func\"" "$TABLE" || { echo "module $m: no Pg_magic_func" >&2; exit 2; }
  objs="$objs $mo"
done
# Publish the exact backend/module inputs for the common application relinker.
# Keep one list so newly admitted contrib modules cannot disappear at relink.
# shellcheck disable=SC2086
printf '%s\n' $objs | LC_ALL=C sort -u > "$ROOT/link/backend-objects.txt"
"$CAPSTONE_CLANG" "${CF[@]}" -std=c11 -O1 -I"$ROOT/link" -c "$SCRIPT_DIR/toolchain/static_modules.c" \
  -o "$ROOT/link/static_modules.o"
log "modules linked in: $(grep -c PGSU_MODULE_END "$TABLE"), $(grep -c PGSU_SYMBOL "$TABLE") functions"
EXTRA=()
# nested lane: a harness-only object, the same in both arms (PG_HARNESS_SHIM: access() and rename() the native route serves).
if [[ -n ${PG_HARNESS_SHIM:-} ]]; then
  "$O/capstone-cc" $OPT $FRCD -c "$PG_HARNESS_SHIM" -o "$ROOT/link/harness-shim.o" || { echo "harness shim failed" >&2; exit 2; }
  EXTRA+=("$ROOT/link/harness-shim.o")
  log "harness shim $(basename "$PG_HARNESS_SHIM") linked"
fi
if [[ ${PGSU_GAP_OBSERVER:-0} == 1 ]]; then
  EXTRA+=("$ROOT/link/spatial-reuse-gap.o")
fi
# shellcheck disable=SC2086
"$O/capstone-cc" ${PG_LINK_EXTRA:-} -o "$ROOT/link/postgres.dom" "$ROOT/link/static_modules.o" \
  "${EXTRA[@]}" $objs src/port/libpgport_srv.a src/common/libpgcommon_srv.a \
  > "$ROOT/link/link.log" 2>&1 || { tail -20 "$ROOT/link/link.log" >&2; exit 2; }
log "delegated application $ROOT/link/postgres.dom"
