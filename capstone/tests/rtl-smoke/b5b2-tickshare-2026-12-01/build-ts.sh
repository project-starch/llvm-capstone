#!/usr/bin/env bash
# b5b2-tickshare payloads: the campaign's own overlays on HZ=250 kernels (trapk/fpga-hz250, trapk/plain-hz250), FW_FAST_RDTIME=y.
main() {
H=${CAPSTONE_HDD:?}; O=$H/tickshare/img
for g in g4mk g1b; do
  FW_EXTRA="FW_FAST_RDTIME=y" nice -n 5 bash $H/trapk/fpga-hz250/make-payload.sh $H/trapk/fpga/spec/SP-B5TL1-$g/ovl $O/CF250-$g > $O/CF250-$g.make.log 2>&1
  echo "CF250-$g rc=$? $(tail -1 $O/CF250-$g.make.log)"
  FW_EXTRA="FW_FAST_RDTIME=y" nice -n 5 bash $H/trapk/plain-hz250/make-payload-plain.sh $H/plaincamp/ovl/$g $O/PLM250-$g > $O/PLM250-$g.make.log 2>&1
  echo "PLM250-$g rc=$? $(tail -1 $O/PLM250-$g.make.log)"
done
grep -h '^CONFIG_HZ' $H/trapk/fpga-hz250/linux-6.1/.config $H/trapk/plain-hz250/linux-6.1/.config
echo BUILD-TS-END
}
main "$@"; exit
