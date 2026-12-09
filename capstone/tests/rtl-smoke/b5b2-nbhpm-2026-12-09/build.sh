#!/usr/bin/env bash
# nbhpm build (runtime lane, 2026-12-09): HPM-counter copies of the nb campaign's SPEC images. Per arm one firmware
# clone of sbi-keep 25b14da6 + sbi-hpm-apply.py (sstc-full kit) with its event list; per group the campaign overlay
# (checked file by file against the campaign image's overlay-files.sha256), /init bracketed by patch-init.py, plus
# /hpmread (the sstc-full kit's binary). Payload makers: copies of the campaign's with only the sbi tree path changed.
main() {
  set -uo pipefail
  local H=${CAPSTONE_HDD:?} K=${CAPSTONE_HDD:?}/nbhpm
  local HR=$H/sstcexp/hpm/ovl-g4mk/hpmread APPLY=$H/sstcexp/hpm/sbi-hpm-apply.py
  declare -A EV=([F]=1,2,22,28,30,31 [S]=1,2,22,28,5,4 [P]=1,2,22,5,4,3)
  declare -A MP=([F]=$H/trapk/fpga-final/make-payload.sh [S]=$H/trapk/fpga-final-spatial/make-payload.sh [P]=$H/trapk/plain/make-payload-plain.sh)
  for a in F S P; do
    local S=$K/sbi-hpm$a
    if [ ! -d $S ]; then
      git clone -q --no-hardlinks $H/sbi-keep $S && git -C $S checkout -q 25b14da6 && python3 $APPLY $S ${EV[$a]} || { echo "FW $a FAIL"; return 1; }
    fi
    local n; n=$(grep -c "$H/sbi-keep " ${MP[$a]}); [ "$n" = 1 ] || { echo "MP $a: $n sbi-keep refs"; return 1; }
    sed "s#$H/sbi-keep #$S #" ${MP[$a]} > $K/mp-$a.sh
  done
  for a in F S P; do for g in g4mk g2i gtr g1b; do
    local src img
    case $a-$g in
      F-*) src=$H/c4/agpkit/ovl-$g img=$H/c4/agpkit/CF-AGP-$g;; S-*) src=$H/c4/agpkit/ovl-$g img=$H/c4/agpkit/CS-AGP-$g;;
      P-gtr) src=$H/gtr/ovl/PLM img=$H/gtr/img/PLM;; P-*) src=$H/plaincamp/ovl/$g img=$H/plaincamp/img/PLM-$g;;
    esac
    (cd $src && find . -type f | sort | xargs sha256sum) | cmp -s - $img/overlay-files.sha256 || { echo "$a-$g: source overlay is not the campaign image's"; return 1; }
    local o=$K/ovl-$a-$g; rm -rf $o; cp -a $src $o; cp $HR $o/hpmread; chmod 755 $o/hpmread
    python3 $K/patch-init.py $o/init > /dev/null || { echo "$a-$g: init patch failed"; return 1; }
    FW_EXTRA="FW_FAST_RDTIME=y" taskset -c 16-31,48-63 nice -n 10 bash $K/mp-$a.sh $o $K/HPM$a-$g > $K/HPM$a-$g.make.log 2>&1
    echo "HPM$a-$g rc=$? $(tail -1 $K/HPM$a-$g.make.log)"
  done; done
  echo NBHPM-BUILD-END
}
main "$@"; exit
