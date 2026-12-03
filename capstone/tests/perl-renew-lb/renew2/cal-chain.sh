#!/bin/bash
# cal-chain.sh (nested lane, 2026-12-03): the calibration boots before the renew2 pre-registration, in order.
main() {
  local R=<hdd>/nested/b5b2/ports/renew2
  for a in s-stock s-full t-stock t-full; do
    echo "$(date '+%F %T') START $a"
    bash $R/twin-renew2.sh $a > $R/$a.out 2>&1; echo "$(date '+%F %T') END $a rc=$? $(tail -1 $R/$a.out)"
  done
  echo "$(date '+%F %T') CAL-CHAIN-DONE"
}
main "$@" >> <hdd>/nested/b5b2/ports/renew2/cal-chain.log 2>&1
exit 0
