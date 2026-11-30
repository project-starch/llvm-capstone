#!/usr/bin/env bash
# build-gtr-images.sh: the gcc train01 kit's three payloads (runtime lane, 2026-12-01), each by the campaign's own
# builder with FW_EXTRA="FW_FAST_RDTIME=y": CF = trapk/fpga-final (b42c8c644), CS = trapk/fpga-final-spatial
# (14f2ef81a), both of gtr/ovl/CF; PLM = trapk/plain/make-payload-plain.sh of gtr/ovl/PLM (rvbase 8db8f9cda).
main() {
set -uo pipefail
H=${CAPSTONE_HDD:?}; G=$H/gtr
for a in CF:fpga-final/make-payload.sh:CF CS:fpga-final-spatial/make-payload.sh:CF PLM:plain/make-payload-plain.sh:PLM; do
  n=${a%%:*}; r=${a#*:}; s=${r%%:*}; o=${r##*:}
  FW_EXTRA="FW_FAST_RDTIME=y" bash $H/trapk/$s $G/ovl/$o $G/img/$n > $G/img/$n.make.log 2>&1
  rc=$?; (cd $G/img/$n && sha256sum fw_payload.bin Image > SHA256SUMS) 2>/dev/null
  echo "$n rc=$rc fw_payload.bin $(cut -c1-64 $G/img/$n/SHA256SUMS 2>/dev/null | head -1) bytes $(stat -c %s $G/img/$n/fw_payload.bin 2>/dev/null)"
done
echo END
}
main "$@"; exit
