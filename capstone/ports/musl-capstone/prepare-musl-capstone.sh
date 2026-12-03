#!/usr/bin/env bash
# Stage a musl source tree with our arch/capstone64 port in place.
#
# arch/capstone64 is a copy of upstream arch/riscv64 with the files from
# arch-capstone64/ overlaid on top, and musl-patches/*.patch are applied to src/ and
# include/. The delta to upstream is therefore `diff -r arch/riscv64
# arch/capstone64` plus musl-patches/, each patch one decision:
# 0001 stdio buffers of 8 KiB (glibc's size) instead of 1 KiB, 0002 a 32 KiB
# getdents buffer instead of 2 KiB, 0003 no fcntl(F_SETFD) round after an open
# that already asked for O_CLOEXEC. Every delegated syscall is a round trip
# through the launcher, so the number of rounds is the port's cost model.
# 0004 and 0005 keep a pointer a capability (pselect's mask, fcntl's lock
# argument). 0006 lays out pthread_cond_t and cnd_t for 16-byte pointers, which
# the upstream layout put over its own ints and past the object's end; 0007
# keeps a thread attribute's stack address as a pointer rather than a long; 0008
# keeps prctl's arguments and the thread-name calls' name pointers. 0009 ports
# mallocng's capability representation for the virtual profile while retaining
# its allocation policy; the physical build keeps the original layout.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/../../tests/capstone-test-env.sh"

MUSL_SRC_DIR=$(bash "$SCRIPT_DIR/fetch-musl.sh" | tail -1)
ARCH_DIR="$MUSL_SRC_DIR/arch/capstone64"

# The series is layered: 0011's startup overlay and 0012-0014 rewrite lines that 0009 added, so once the series
# is in, an earlier patch no longer reverse-applies on its own and "already applied" cannot be read patch by patch.
# The prepared tree therefore records the series it carries (the sha256 of every patch, in order) in
# .capstone-musl-series: the same series makes this a no-op, a different one is an error that asks for a fresh tree,
# never a partial re-apply.
stamp="$MUSL_SRC_DIR/.capstone-musl-series"
series=$(cd "$SCRIPT_DIR/musl-patches" && sha256sum -- *.patch)
if [ -f "$stamp" ]; then
  if [ "$(cat "$stamp")" != "$series" ]; then
    echo "prepare failed: $MUSL_SRC_DIR carries a different musl patch series ($stamp); remove the tree and prepare again" >&2
    exit 1
  fi
else
  # A tree with no record: fresh from the archive, or prepared before the record existed.
  # The startup overlay changes glue.h, whose complete content is in patch
  # 0009. Undo this final overlay before checking the older patch's context.
  startup_patch="$SCRIPT_DIR/musl-patches/0011-linux-trap-startup.patch"
  if patch -d "$MUSL_SRC_DIR" -p1 -R --dry-run -s -f < "$startup_patch" >/dev/null 2>&1; then
    patch --no-backup-if-mismatch -d "$MUSL_SRC_DIR" -p1 -R -s -f < "$startup_patch"
  fi
  # Patches apply once: a patch that is already in (reverse applies cleanly) is
  # skipped, one that fits neither way is an error, not a silent partial tree.
  for patch in "$SCRIPT_DIR"/musl-patches/*.patch; do
    if patch --no-backup-if-mismatch -d "$MUSL_SRC_DIR" -p1 -R --dry-run -s -f < "$patch" > /dev/null 2>&1; then
      continue
    fi
    patch --no-backup-if-mismatch -d "$MUSL_SRC_DIR" -p1 -N -s -f < "$patch" || {
      echo "prepare failed: $patch does not apply to $MUSL_SRC_DIR" >&2
      exit 1
    }
  done
  printf '%s\n' "$series" > "$stamp"
fi

python3 "$SCRIPT_DIR/check-mallocng-policy.py" "$MUSL_SRC_DIR" \
  "${MUSL_ARCHIVE:-${MUSL_CACHE_ROOT:-$CAPSTONE_TMP_ROOT/musl-src}/musl-${MUSL_VERSION:-1.2.5}.tar.gz}" >&2

rm -rf "$ARCH_DIR"
cp -r "$MUSL_SRC_DIR/arch/riscv64" "$ARCH_DIR"
cp -a "$SCRIPT_DIR/arch-capstone64/." "$ARCH_DIR/"

# The arch's math. musl selects src/math/$(ARCH)/*.c over the generic C through
# its REPLACED_OBJS rule; the port's arch is capstone64, so lay a capstone64 math
# directory beside arch/capstone64. These files mirror upstream arch/riscv64's
# math (fsqrt.d, fabs.d, fmadd.d, fmax.d, fmin.d, fsgnj.d and the .s forms) but
# guard on __capstone_flen, which clang defines from the enabled F/D features
# (clang/lib/Basic/Targets/Capstone.cpp), not __riscv_flen, which it never
# defines. So the virtual profile (F and D on, __capstone_flen 64) gets the
# hardware instructions and the physical profile (no F/D, __capstone_flen
# undefined) falls back to the generic C exactly as riscv64 does. survey-musl-
# capstone.py applies the REPLACED_OBJS rule so only the capstone64 form is
# archived.
MATH_DIR="$MUSL_SRC_DIR/src/math/capstone64"
rm -rf "$MATH_DIR"
mkdir -p "$MATH_DIR"
cp -a "$SCRIPT_DIR/src-math-capstone64/." "$MATH_DIR/"

# Generated headers, exactly as musl's Makefile builds them (Makefile:98-106).
# Done here rather than by `make` because configure cannot probe a target it
# cannot link for, and the survey only needs the headers, not a build system.
mkdir -p "$MUSL_SRC_DIR/obj/include/bits" "$MUSL_SRC_DIR/obj/src/internal"
sed -f "$MUSL_SRC_DIR/tools/mkalltypes.sed" \
    "$ARCH_DIR/bits/alltypes.h.in" \
    "$MUSL_SRC_DIR/include/alltypes.h.in" \
    > "$MUSL_SRC_DIR/obj/include/bits/alltypes.h"
cp "$ARCH_DIR/bits/syscall.h.in" "$MUSL_SRC_DIR/obj/include/bits/syscall.h"
sed -n -e 's/__NR_/SYS_/p' < "$ARCH_DIR/bits/syscall.h.in" \
    >> "$MUSL_SRC_DIR/obj/include/bits/syscall.h"
printf '#define VERSION "%s"\n' "${MUSL_VERSION:-1.2.5}" \
    > "$MUSL_SRC_DIR/obj/src/internal/version.h"

for required in obj/include/bits/alltypes.h obj/include/bits/syscall.h \
                arch/capstone64/syscall_arch.h \
                arch/capstone64/pthread_arch.h \
                arch/capstone64/bits/setjmp.h; do
  [[ -s "$MUSL_SRC_DIR/$required" ]] || {
    echo "prepare failed, missing or empty: $MUSL_SRC_DIR/$required" >&2
    exit 1
  }
done

printf '%s\n' "$MUSL_SRC_DIR"
