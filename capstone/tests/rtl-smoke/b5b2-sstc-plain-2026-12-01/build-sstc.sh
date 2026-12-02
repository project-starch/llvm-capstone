#!/usr/bin/env bash
# Plain Sstc experiment, config (c): the Plain campaign's own overlays with the Sstc DTB (riscv,isa "rv64imafdc_sstc").
main() {
H=${CAPSTONE_HDD:?}; O=$H/sstcexp/img
for g in g4mk g1b; do
  DTB=$H/trapk/plain/caplifive-plain-sstc.dtb FW_EXTRA="FW_FAST_RDTIME=y" nice -n 5 bash $H/trapk/plain/make-payload-plain.sh $H/plaincamp/ovl/$g $O/PLMs-$g > $O/PLMs-$g.make.log 2>&1
  echo "PLMs-$g rc=$? $(tail -1 $O/PLMs-$g.make.log)"
done
echo BUILD-SSTC-END
}
main "$@"; exit
