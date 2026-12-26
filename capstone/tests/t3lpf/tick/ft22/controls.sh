#!/bin/bash
# controls.sh (nested lane, 2026-12-26): ft-tick-read.py's positive and negative controls, one result line each:
# label, expected rc, got rc, the reader's last line. The edited captures in ctl/ were made from tktwin/ft22-mem's
# boot.log (c6: table re-encoded unchanged; n1 table cut; n2 one sha hex digit flipped; n3 a @@SPEC-END removed;
# n4 the last up1 moved past the table; n5 a stage's block duplicated; n6 lost=1 written into the header, re-encoded
# with a matching sha; n11 every 50th record's MTI-from-U count set to 1; c12 the two stage names swapped).
H=${CAPSTONE_HDD:?}; F=$H/nested/t3lpf/ft22read; R=$F/ft-tick-read.py; T=$H/nested/t3lpf/tktwin; TW="--icount-shift 7 --expect-delta 78125"
run() { local lab=$1 exp=$2; shift 2; local o; o=$(python3 -I $R "$@" 2>&1); local rc=$?
  echo "CTL $lab expect rc=$exp got rc=$rc $([ $rc = $exp ] && echo AS-EXPECTED || echo UNEXPECTED) :: $(echo "$o" | tail -1 | cut -c1-150)"; }
run pos-ft22-on 0 $T/ft22-on/boot.log $TW
run pos-ft22-mem 0 $T/ft22-mem/boot.log $TW
run c6-reencoded 0 $F/ctl/c6-reenc.log $TW
run n1-cut-table 2 $F/ctl/n1-cut.log $TW
run n2-sha-flip 2 $F/ctl/n2-sha.log $TW
run n3-no-spec-end 2 $F/ctl/n3-noend.log $TW
run n4-up1-past-table 1 $F/ctl/n4-trunc.log $TW
run n5-dup-stage 2 $F/ctl/n5-dup.log $TW
run n6-lost-1 2 $F/ctl/n6-lost.log $TW
run n7-no-icount-shift 1 $T/ft22-mem/boot.log
run n8-board-delta-on-twin 1 $T/ft22-mem/boot.log --icount-shift 7
run n9-t3pl-twin 2 $T/pl-on/boot.log $TW
run n10-t3pl-board 2 $H/vkc/run/b1-T3KP-20261219-01-TK-SC-LPF-t3pl/uart.txt
run n11-mti-every-50th 1 $F/ctl/n11-mti.log $TW
run c12-stages-swapped 0 $F/ctl/c12-swap.log $TW
echo "CTL-DONE"
