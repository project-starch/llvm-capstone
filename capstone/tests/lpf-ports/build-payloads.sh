#!/bin/bash
# build-payloads.sh (nested lane, 2026-12-11): CF-SC-LPF-gtrpool and CF-SC-LPF-ftsv, relinked exactly as lpfkit-sc made
# CF-SC-LPF-gtr (build-agp.sh: trapk/fpga-final/make-payload.sh, FW_FAST_RDTIME=y) and CF-SC-LPF-ft (build-ft-x264.sh:
# vc4kab/make-payload-ft.sh kcf), both with DTB=trapk/fpga-final/caplifive-b5b2-sstc.dtb (timer (c), _sstc).
main() {
  local H=<hdd>/capstone X=<hdd>/capstone/nested/lpfports
  local DT=$H/trapk/fpga-final/caplifive-b5b2-sstc.dtb
  [ -e $X/CF-SC-LPF-gtrpool ] || { DTB=$DT FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $H/trapk/fpga-final/make-payload.sh $X/ovl-gtrpool $X/CF-SC-LPF-gtrpool > $X/CF-SC-LPF-gtrpool.make.log 2>&1; echo "CF-SC-LPF-gtrpool rc=$? $(tail -1 $X/CF-SC-LPF-gtrpool.make.log)"; }
  [ -e $X/CF-SC-LPF-ftsv ] || { DTB=$DT taskset -c 16-31,48-63 nice -n 10 bash $H/vc4kab/make-payload-ft.sh kcf $X/ovl-ftsv $X/CF-SC-LPF-ftsv > $X/CF-SC-LPF-ftsv.make.log 2>&1; echo "CF-SC-LPF-ftsv rc=$? $(tail -1 $X/CF-SC-LPF-ftsv.make.log)"; }
  echo PAYLOADS-DONE
}
main "$@" > <hdd>/capstone/nested/lpfports/build-payloads.out 2>&1; exit
