#!/usr/bin/env bash
# build-train-images.sh: the train kit's payloads (runtime lane, 2026-12-01), each by the campaign's own builder with
# FW_EXTRA="FW_FAST_RDTIME=y", as b5b2-gcctrain: CF = trapk/fpga-final (b42c8c644) and CS = trapk/fpga-final-spatial
# (14f2ef81a), both of trainlb/ovl/CF-<stage>; PLM = trapk/plain/make-payload-plain.sh of trainlb/ovl/PLM-<stage>.
main() {
set -uo pipefail
H=${CAPSTONE_HDD:?}; G=$H/trainlb
mkdir -p $G/img
for o in $G/ovl/CF-*/; do
  s=$(basename $o); s=${s#CF-}
  for a in CF:fpga-final/make-payload.sh:CF CS:fpga-final-spatial/make-payload.sh:CF PLM:plain/make-payload-plain.sh:PLM; do
    n=${a%%:*}; r=${a#*:}; b=${r%%:*}; v=${r##*:}
    d=$G/img/$n-$s
    [ -e $d ] && { echo "$n-$s exists, skipped"; continue; }
    FW_EXTRA="FW_FAST_RDTIME=y" bash $H/trapk/$b $G/ovl/$v-$s $d > $d.make.log 2>&1
    rc=$?
    echo "$n-$s rc=$rc fw_payload.bin $(sha256sum $d/fw_payload.bin 2>/dev/null | cut -c1-16) bytes $(stat -c %s $d/fw_payload.bin 2>/dev/null)"
  done
done
echo END
}
main "$@"; exit
