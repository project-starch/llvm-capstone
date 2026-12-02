#!/bin/bash
# post-route rev_node cell census, base b42c8c644 (its seal's own routed dcp) then crevoke-sstc-exp eb0eed044
main() {
  C=/mnt/hdd/<user>/synth/census-revnode; cd $C || exit 1
  one() { local dcp=$1 out=$2 tag=$3
    LIMIT_GB=16 POLL=15 BLIND_POLLS=160 TRACE=$C/outer-mem-$tag.log \
    bash /mnt/hdd/opt/Xilinx/tools/vivado-guard.sh taskset -c 16-31,48-63 \
      apptainer exec --bind /mnt/hdd /mnt/hdd/<user>/synth-kit/img/ubuntuvnc.sif bash -lc \
      "cd $C && source /mnt/hdd/opt/Xilinx/Vivado/2024.2/settings64.sh && export XILINXD_LICENSE_FILE=/mnt/hdd/opt/Xilinx/license/Xilinx.lic && vivado -mode batch -nojournal -nolog -source dump.tcl -tclargs $dcp $out" \
      > $C/run-$tag.log 2>&1
    echo "exit=$?" >> $C/run-$tag.log; }
  one /mnt/hdd/<user>/synth/b5b2r77f-b42c8c644-full/corev_apu/fpga/work-fpga/ariane_xilinx_routed.dcp $C/base-routed.txt base-routed
  one /mnt/hdd/<user>/synth/cxs-eb0eed044-full-out/x/synth-eb0eed044c26-exit0/work-fpga/ariane_xilinx_routed.dcp $C/exp-routed.txt exp-routed
  echo ROUTED-CENSUS-DONE >> $C/run-exp-routed.log
  exit
}
main "$@"
