#!/usr/bin/env bash
# build-plain-train.sh: the Optimized train campaign's Plain payloads (runtime lane, 2026-12-15): each make-plain-train.py
# overlay through trapk/plain/make-payload-plain.sh with FW_FAST_RDTIME=y and the _sstc Plain DTB, as b5b2-plainc built
# PLM-SC-*. One at a time (the builder holds its own lock).
main() {
  set -uo pipefail
  local H=${CAPSTONE_HDD:?} P=${CAPSTONE_HDD:?}/plaintrain D=${CAPSTONE_HDD:?}/trapk/plain/caplifive-plain-sstc.dtb
  for o in $P/ovl/PLM-*-native; do g=$(basename $o); [ -d $o ] || continue
    rm -rf $P/img/$g; mkdir -p $P/img
    DTB=$D FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $H/trapk/plain/make-payload-plain.sh $o $P/img/$g > $P/img/$g.make.log 2>&1
    echo "$g rc=$? $(stat -c %s $P/img/$g/fw_payload.bin 2>/dev/null) B $(tail -1 $P/img/$g.make.log | cut -c1-120)"; done
  echo PLAINTRAIN-BUILD-END
}
main "$@"; exit
