#!/usr/bin/env bash
# b5b2-fasttimer images: the campaign's own CF and Plain overlays (g4mk, g1b) unchanged, on the campaign kernels, with the
# firmware built from the sbi-fasttimer branch (runtime/fast-timer): FW_FAST_RDTIME=y FW_FAST_TIMER=y.
main() {
H=${CAPSTONE_HDD:?}; F=$H/fasttimer
for g in g4mk g1b; do
  FW_EXTRA="FW_FAST_RDTIME=y FW_FAST_TIMER=y" nice -n 5 bash $F/make-payload-ft-full.sh $H/trapk/fpga/spec/SP-B5TL1-$g/ovl $F/img/CFT-$g > $F/img/CFT-$g.make.log 2>&1
  echo "CFT-$g rc=$? $(tail -1 $F/img/CFT-$g.make.log)"
  FW_EXTRA="FW_FAST_RDTIME=y FW_FAST_TIMER=y" nice -n 5 bash $F/make-payload-ft-plain.sh $H/plaincamp/ovl/$g $F/img/PLMT-$g > $F/img/PLMT-$g.make.log 2>&1
  echo "PLMT-$g rc=$? $(tail -1 $F/img/PLMT-$g.make.log)"
done
echo BUILD-FASTTIMER-END
}
main "$@"; exit
