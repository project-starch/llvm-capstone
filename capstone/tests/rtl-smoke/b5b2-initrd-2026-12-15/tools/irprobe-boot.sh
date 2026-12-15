#!/bin/bash
# irprobe-boot.sh BRD OUT (board lane, 2026-12-15): the b5b2-initrd PREREG's board probe (888427e74bed): xz test with its input
# in the external initrd, CF probe payload 0f1ff61261b4f06d on vc4k e4040462f, run-one-j-rt.sh, BND 9000, graded by
# grade-spec-chain-v2.py (b976d2884c8c42d5) with STAGES=B5TL1-557.xz_r. No flash: run-one-j reads the seal back before and after.
main() {
  set -u; BRD=${1:?board}; OUT=${2:?out}; H=<HDD>/capstone; W=$H/irkit; X=$H/b5b2linux
  IMG=$W/probe-xz/CF/fw_payload.bin; ISHA=0f1ff61261b4f06dd5528afb00df3b056698fb7269a62fff0e1db8f5c24a63c5
  G=$X/grade-spec-chain-v2.py; [ "$(sha256sum $G | cut -c1-16)" = b976d2884c8c42d5 ] || { echo "STOP: grader is not b976d2884c8c42d5"; exit 2; }
  [ "$(sha256sum $X/run-one-j-rt.sh | cut -c1-16)" = a1f0498e18b51242 ] || { echo "STOP: run-one-j-rt.sh changed"; exit 2; }
  [ "$(sha256sum $X/run-one-j.sh | cut -c1-16)" = d707c8cf4450d37a ] || { echo "STOP: run-one-j.sh changed"; exit 2; }
  [ "$(sha256sum $X/run_sup_bare-linux6.py | cut -c1-16)" = fed0540b93cb7fec ] || { echo "STOP: linux6 changed"; exit 2; }
  [ "$(python3 -I $H/vkc/dtb16.py $IMG)" = 33472c773f85e0eb ] || { echo "STOP: the payload's DTB is not 33472c773f85e0eb"; exit 2; }
  B=${DRY_SEAL:-caplifive_ids55-native-tagcache-mlp-fpieee-hpmreplay-dynbypass3-dtlb64-shrinkfix-ic32k-r72-stcnoclaim-twc16k-merge-f2-hpmtag-lrscfix-tagoverlap6c-pagedtbl-r76-r75d-b5b2n-crev4b-wap-flu-r80-r77-ic64b-crvc2-nstag-vc4k_e4040462f}
  BS=$(sha256sum $H/bitstreams/$B.bit 2>/dev/null | cut -d' ' -f1); [ "${BS:0:16}" = 968ff1feae02b598 ] || { echo "STOP: the seal file $B.bit is not 968ff1feae02b598"; exit 2; }
  export LX_SEAL=$B LX_SEAL_SHA=$BS LX_SILENCE_S=1200
  export LX_INITRD=$W/probe-xz/initrd.cpio:4b466d837fb9f8573995eccd3e509adbaa292a06fccc44a21338636e791738f0:0x98000000
  export PF_OUT=$W/probe-xz/preflight.txt PF_LINE="exit 0 GO (irkit/probe-xz/preflight.txt)"
  echo "$(date -u +%FT%TZ) irprobe: board $BRD, $OUT"
  bash $X/run-one-j-rt.sh $OUT $IMG $ISHA 170 9000 $G "b5b2-initrd probe (xz test, initrd)" $BRD $OUT.grade-v2 B5TL1-557.xz_r; r=$?
  echo "$(date -u +%FT%TZ) irprobe: rc=$r; $(grep -h 'RUN END\|GRADE\|STOP' $OUT/chain.log 2>/dev/null | cut -c4-200 | tr '\n' ' ')"
}
main "$@"; exit
