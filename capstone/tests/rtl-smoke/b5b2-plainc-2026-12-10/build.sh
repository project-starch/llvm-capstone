#!/usr/bin/env bash
# plainc build (runtime lane, 2026-12-10): Plain (nb-plain) timer-(c) images for the timed Full/Plain-under-(c) rows:
# PLM-SC-mcf = plaincamp's g1b overlay cut to mcf (as nol3ab cut CF-AGP-g1b to CF-AGP-mcf), PLM-SC-ft = the campaign's
# PLM-ft overlay (nested fulltest ovl1/plm); both by trapk/plain/make-payload-plain.sh with FW_FAST_RDTIME=y (as every
# campaign Plain image) and the _sstc DTB. gtr (c) is sstcnb's PLM-SC-gtr.
main() {
  set -uo pipefail
  local H=${CAPSTONE_HDD:?} P=${CAPSTONE_HDD:?}/plainc D=${CAPSTONE_HDD:?}/trapk/plain/caplifive-plain-sstc.dtb
  for a in mcf:$P/ovl-mcf ft:$H/nested/b5b2/fulltest/ovl1/plm; do g=${a%%:*} o=${a#*:}
    rm -rf $P/PLM-SC-$g; DTB=$D FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $H/trapk/plain/make-payload-plain.sh $o $P/PLM-SC-$g > $P/PLM-SC-$g.make.log 2>&1
    echo "PLM-SC-$g rc=$? $(tail -1 $P/PLM-SC-$g.make.log)"; done
  echo PLAINC-BUILD-END
}
main "$@"; exit
