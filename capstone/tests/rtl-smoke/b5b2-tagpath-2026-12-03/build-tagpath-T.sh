#!/usr/bin/env bash
# b5b2-tagpath images: the campaign's CF and CS overlays (g1b, g2i, g4mk, gcc train) with /hpmread snapshots (mkinit.py),
# on the campaign kernels (fpga-final, fpga-final-spatial) and the HPM firmware clone sbi-hpmT (events 24, 25, 26, 6, 28, 2,
# scounteren 3-8), FW_FAST_RDTIME=y.
main() {
H=${CAPSTONE_HDD:?}; P=$H/tagpath
for g in g4mk g2i gtr g1b; do
  FW_EXTRA="FW_FAST_RDTIME=y" nice -n 5 bash $P/make-payload-T.sh $P/ovl-$g $P/imgT/TAGF-$g > $P/imgT/TAGF-$g.make.log 2>&1
  echo "TAGF-$g rc=$? $(tail -1 $P/imgT/TAGF-$g.make.log)"
  FW_EXTRA="FW_FAST_RDTIME=y" nice -n 5 bash $P/make-payload-T-spatial.sh $P/ovl-$g $P/imgT/TAGS-$g > $P/imgT/TAGS-$g.make.log 2>&1
  echo "TAGS-$g rc=$? $(tail -1 $P/imgT/TAGS-$g.make.log)"
done
echo BUILD-TAGPATH-T-END
}
main "$@"; exit
