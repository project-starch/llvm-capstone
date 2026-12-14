#!/usr/bin/env bash
# build-ffmpeg-lpf.sh (nested lane, 2026-12-14): build-ffmpeg-t3.sh on the Optimized footing: t3lpf/env.sh (the LPF SDK and flags, llvm-parity tools) and the lp64d runtime headers ($RTINC) for the shim; nothing else changed.
# Its header follows: build-ffmpeg-t3.sh (nested lane, 2026-11-30): Table 3's FFmpeg on B5b-2's trap route. A copy of the lane's
# nested/ffmpeg/build-domain-native.sh (the native-route recipe described below) with three changes, nothing else:
#  - the SDK is the trap-route application SDK (b5b2/env.sh $CC: c4/b5b2spec/sdk-trap, llvm-c9) and the codegen flags
#    are the Full arm's (env.sh $FULLF = the cclever BASE set + FRCDKMSa3/extra-flags), as every other Table 3 image;
#  - the protected arm compiles against the trap tree's runtime headers (b5b2/wt-trap) and force-includes
#    ports/oneop-shim.h, because 0003 calls the two-operand capstone_cap_revoke_child, illegal on B5b-2;
#  - the gate tools come from env.sh's CAPSTONE_LLVM_BIN.
# Source: each FFAPP_WORK is seeded with the lane's board image set w4's prepared tree (nested/ffmpeg/w4-none/
# src-hooks-only, w4-sublet/src-sublet-q15, both .ffapp-prepared, pool key a08a5bd0dcb2), so the script uses them as
# they are: the worktree's 0003 is now dev's renew revision (d23e661768f4), which the Q-15 repair does not fit, and
# the native rows ran on w4. The program sources (ports/ffmpeg/app/src) have no commit since 2026-11-14.
# --- the native recipe's header follows ---
# nested lane: FFmpeg 9.0.1's decoder (matroska -> mpeg4) as a NATIVE-ROUTE domain, derived from the port's
# capstone/ports/ffmpeg/app/host/build-domain.sh (wt-nested). What changed, and why:
#  - the SDK is FRCDKMS (llvm-c9; wt-ms runtime and libc, native_io, heap lifetimes ON), as speedtest1, CPython and
#    PostgreSQL here, because the SDK the port builds is dev's, which has no native-route syscall path; so neither
#    build-sdk.sh nor the port's own musl archive is used, and capstone-cc supplies libc and its headers (the port's
#    -nostdinc/-isystem musl paths, -ffreestanding, -fno-builtin and -fno-jump-tables are dropped with them);
#  - every compile (libraries and program) takes -O2 plus the FRCDKMS codegen flags (FRCD), as the other apps;
#  - the program is compiled by capstone-cc too, and the input path is RELATIVE (input.mkv): a native task cannot
#    open a path above its run directory;
#  - only the full decoder (M5) and its flipped-input control are built; the staged M1-M4/M6 images, the diagnostic
#    images and the safety fixtures are not needed for a timing run. The C-50 scan gate and the budget check stay.
# Usage: FFAPP_WORK=<fresh dir> FFAPP_SUBLET=0|1 build-domain-native.sh
set -euo pipefail
APP_DIR=<hdd>/capstone/wt-nested/capstone/ports/ffmpeg/app; SCRIPT_DIR=$APP_DIR/host
source <hdd>/capstone/nested/t3lpf/env.sh
WORK=${FFAPP_WORK:?}; JOBS=${FFAPP_JOBS:-12}; INPUT=${FFAPP_INPUT:-input.mkv}
ORDER_CEILING=$(( ${FFAPP_ORDER_CEILING_MB:-256} * 1024 * 1024 ))
SUBLET=${FFAPP_SUBLET:-0}; case $SUBLET in 0|1) ;; *) echo "FFAPP_SUBLET must be 0 or 1" >&2; exit 2 ;; esac
# (FFAPP_ARM is not read here: the SDK is env.sh's trap SDK.)
O=$(dirname "$CC")
FRCD="$FULLF"
OPT=${FFAPP_OPT:--O2}
# -fno-builtin, as the port's qualified build: with builtins on, this compiler's FFmpeg faults in avformat_open_input
# (cause 24, an untagged pointer reaching __libc_free; bisection 2026-11-15: -fno-builtin alone or -ffreestanding
# fixes it, -fno-jump-tables does not, and dropping the FRCD flags does not). Reported to the compiler lane.
NOBUILTIN=${FFAPP_NOBUILTIN:--fno-builtin}
# Bisection knobs (default off = the configuration described above): FFAPP_NO_FRCD=1 drops the FRCDKMS codegen
# flags; FFAPP_EXTRA_CFLAGS adds flags to every compile.
[ "${FFAPP_NO_FRCD:-0}" = 1 ] && FRCD=
FRCD="$FRCD $NOBUILTIN ${FFAPP_EXTRA_CFLAGS:-}"
# The post-link gates use the SDK's own compiler's tools (sdk.json "cc"). They must exist: a missing llvm-readelf
# once made the TPREL count print 0 having checked nothing (w5, 15 Nov), because the count swallows failures.
for t in llvm-readelf llvm-objdump llvm-nm; do [ -x "$CAPSTONE_LLVM_BIN/$t" ] || { echo "missing $CAPSTONE_LLVM_BIN/$t" >&2; exit 1; }; done
echo "gate tools: $CAPSTONE_LLVM_BIN"
export CAPSTONE_SDK=$O PATH=$O:$CAPSTONE_LLVM_BIN:$PATH
"$O/capstone-cc" --check-toolchain
FFEXTRA=(); [[ $SUBLET == 1 ]] && FFEXTRA+=(-I"$RTINC" -include "$B5/ports/oneop-shim.h")
# Both arms carry the buffer-pool port's 0001 event hooks, trace.h and the app's no-op recorder/observer: 0003 is
# written against them, and they cost a call per pool event. The unprotected arm is the protected tree with 0003
# reverse-applied at fuzz 0, so the two trees differ in exactly 0003's hunks (FFAPP_SUBLET=0 is NOT the port's
# plain tree, which has no hooks at all).
SRCS=$(bash "$SCRIPT_DIR/prepare-source.sh" --sublet | tail -1)
P3=$(ls "$APP_DIR"/../buffer-pool/patches/ffmpeg-9.0.1-0003-*.patch)
if [[ $SUBLET == 1 ]]; then
  # The protected arm adds the nested lane's Q-15 placement repair of 0003 (FFAPP_Q15=0 leaves it out), with
  # capstone/representable.h from lane q15-placement 57215acb2dbb on the include path.
  if [ "${FFAPP_Q15:-1}" = 1 ]; then
    Q=<hdd>/capstone/nested/ffmpeg/ffmpeg-9.0.1-0003-q15-pool-placement.patch
    SRC=$WORK/src-sublet-q15
    if [ ! -f "$SRC/.ffapp-prepared" ]; then
      [ -e "$SRC.tmp" ] && { echo "$SRC.tmp exists; use a fresh FFAPP_WORK" >&2; exit 2; }
      cp -a "$SRCS" "$SRC.tmp"
      patch -d "$SRC.tmp" -p1 --batch --forward --fuzz=0 < "$Q" > /dev/null || { echo "the Q-15 repair does not apply at fuzz 0" >&2; exit 1; }
      mv "$SRC.tmp" "$SRC"
    fi
    FFEXTRA+=(-I<hdd>/capstone/nested/ffmpeg/include)
  else SRC=$SRCS; fi
else
  SRC=$WORK/src-hooks-only
  if [ ! -f "$SRC/.ffapp-prepared" ]; then
    [ -e "$SRC.tmp" ] && { echo "$SRC.tmp exists; use a fresh FFAPP_WORK" >&2; exit 2; }
    cp -a "$SRCS" "$SRC.tmp"
    patch -d "$SRC.tmp" -R -p1 --batch --fuzz=0 < "$P3" > /dev/null || { echo "0003 does not reverse at fuzz 0" >&2; exit 1; }
    mv "$SRC.tmp" "$SRC"
  fi
fi
echo "source $SRC"
OUT=$WORK/domain; XB=$OUT/ffmpeg-build; mkdir -p "$XB"
CONFIGURE_OPTS=(--disable-everything --disable-autodetect --disable-doc --disable-network --disable-asm --disable-inline-asm
  --optflags="$OPT"
  --disable-pthreads --disable-programs --disable-debug --disable-iconv
  --disable-swresample --disable-swscale --disable-avfilter --disable-avdevice
  --enable-demuxer=matroska --enable-decoder=mpeg4 --enable-parser=mpeg4video
  --enable-protocol=file --enable-static --disable-shared)
CONFIG_EDIT='s/^#define HAVE_POSIX_MEMALIGN 1$/#define HAVE_POSIX_MEMALIGN 0/; s/^#define HAVE_MEMALIGN 1$/#define HAVE_MEMALIGN 0/'
( cd "$XB" && "$SRC/configure" --enable-cross-compile --cc="$O/capstone-cc" --ld="$O/capstone-cc" \
    --arch=riscv64 --target-os=none --extra-cflags="$FRCD -D_GNU_SOURCE -Wno-int-conversion${FFEXTRA[*]:+ ${FFEXTRA[*]}}" \
    --extra-ldflags="" --extra-libs="" "${CONFIGURE_OPTS[@]}" > configure.log 2>&1 ) \
  || { echo "FFmpeg configure failed; see $XB/configure.log and $XB/ffbuild/config.log" >&2; exit 1; }
sed -i "$CONFIG_EDIT" "$XB/config.h"
grep -qx '#define HAVE_POSIX_MEMALIGN 0' "$XB/config.h" || { echo "config.h override did not take" >&2; exit 1; }
make -C "$XB" -j"$JOBS" libavformat/libavformat.a libavcodec/libavcodec.a libavutil/libavutil.a > "$XB/build.log" 2>&1 \
  || { echo "FFmpeg domain build failed; see $XB/build.log" >&2; exit 1; }
FFLIBS=("$XB/libavformat/libavformat.a" "$XB/libavcodec/libavcodec.a" "$XB/libavutil/libavutil.a")
APPF=($OPT $FRCD -D_GNU_SOURCE -Wno-int-conversion -I"$XB" -I"$SRC" -I"$APP_DIR/src/shared" "${FFEXTRA[@]}")
"$O/capstone-cc" "${APPF[@]}" -c "$APP_DIR/src/shared/ffapp_decode.c" -o "$OUT/ffapp_decode.o"
for v in m5:"$INPUT" m5flip:"${INPUT%.mkv}.flip.mkv"; do
  n=${v%%:*} in=${v#*:}
  "$O/capstone-cc" "${APPF[@]}" -DFFAPP_STOP_AT=5 -DFFAPP_INPUT="\"$in\"" -c "$APP_DIR/src/capstone-domain/ffapp_domain.c" -o "$OUT/ffapp_domain_$n.o"
  "$O/capstone-cc" ${FFAPP_LINK_EXTRA:-} -o "$OUT/ffapp_$n.dom" "$OUT/ffapp_domain_$n.o" "$OUT/ffapp_decode.o" "${FFLIBS[@]}" > "$OUT/link-$n.log" 2>&1 \
    || { tail -20 "$OUT/link-$n.log" >&2; echo "link failed: $n" >&2; exit 1; }
done
# TLS: llvm-c9's lld mis-relaxes Capstone TPREL sequences (nested/cpy/tprel-repro); count them in every input object.
tp=0; for o in "$OUT"/*.o; do n=$("$CAPSTONE_LLVM_BIN/llvm-readelf" -r "$o" | grep -c TPREL || true); tp=$((tp + n)); done
for a in "${FFLIBS[@]}"; do n=$("$CAPSTONE_LLVM_BIN/llvm-readelf" -r "$a" 2>/dev/null | grep -c TPREL || true); tp=$((tp + n)); done
echo "TPREL relocations in the inputs: $tp"
"$CAPSTONE_LLVM_BIN/llvm-objdump" -d --no-show-raw-insn "$OUT/ffapp_m5.dom" > "$OUT/ffapp_m5.dis"
python3 "$SCRIPT_DIR/scan-addi-sp.py" "$OUT/ffapp_m5.dis" || { echo "C-50 GATE: integer sp/s0 address used as a store base" >&2; exit 1; }
w=$("$CAPSTONE_LLVM_BIN/llvm-nm" "$OUT/ffapp_m5.dom" | grep -cE ' [wv] ' || true); [ "$w" = 0 ] || { echo "LINK GATE: $w undefined weak symbols" >&2; exit 1; }
(cd "$OUT" && sha256sum ffapp_m5.dom ffapp_m5flip.dom) | tee "$OUT/SHA256SUMS"
echo "FFMPEG-NATIVE-DONE $OUT"
