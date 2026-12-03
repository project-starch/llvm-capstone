#!/usr/bin/env bash
# b5b2-tickshare2 payloads: the remaining stages' own overlays on the HZ=250 kernels (trapk/fpga-hz250, trapk/plain-hz250),
# FW_FAST_RDTIME=y, as b5b2-tickshare: gcc train (gtr/ovl), imagick (g2i), x264 (x264b).
main() {
H=${CAPSTONE_HDD:?}; O=$H/tickshare/img2
for spec in gtr:$H/gtr/ovl/CF:$H/gtr/ovl/PLM g2i:$H/trapk/fpga/spec/SP-B5TL1-g2i/ovl:$H/plaincamp/ovl/g2i x264b:$H/trapk/fpga/spec/SP-B5TL1-x264b/ovl:$H/plaincamp/ovl/x264b; do
  g=${spec%%:*}; r=${spec#*:}; cf=${r%%:*}; pl=${r#*:}
  FW_EXTRA="FW_FAST_RDTIME=y" nice -n 5 bash $H/trapk/fpga-hz250/make-payload.sh $cf $O/CF250-$g > $O/CF250-$g.make.log 2>&1
  echo "CF250-$g rc=$? $(tail -1 $O/CF250-$g.make.log)"
  FW_EXTRA="FW_FAST_RDTIME=y" nice -n 5 bash $H/trapk/plain-hz250/make-payload-plain.sh $pl $O/PLM250-$g > $O/PLM250-$g.make.log 2>&1
  echo "PLM250-$g rc=$? $(tail -1 $O/PLM250-$g.make.log)"
done
grep -h '^CONFIG_HZ=' $H/trapk/fpga-hz250/linux-6.1/.config $H/trapk/plain-hz250/linux-6.1/.config
echo BUILD-TS2-END
}
main "$@"; exit
