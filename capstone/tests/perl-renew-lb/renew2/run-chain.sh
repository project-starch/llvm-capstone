#!/bin/bash
# run-chain.sh (nested lane, 2026-12-03): the renew2 runs registered after the pre-registration, in order.
# Waits for the calibration chain's CAL-CHAIN-DONE line, runs the three suns.pl boots, then waits for the marker
# T-AMENDED (created only after the amendment carrying test.pl's calibration rows is pushed) before the three
# test.pl boots. Each boot is twin-renew2.sh; a boot's failure does not stop the chain. Ends with RUN-CHAIN-DONE.
main() {
  local R=<hdd>/nested/b5b2/ports/renew2 a
  echo "$(date '+%F %T') WAIT CAL-CHAIN-DONE"
  until command grep -q CAL-CHAIN-DONE $R/cal-chain.log; do sleep 60; done
  for a in s-fullren-r1 s-fullren-r2 s-full-r2; do
    echo "$(date '+%F %T') START $a"
    bash $R/twin-renew2.sh $a > $R/$a.out 2>&1; echo "$(date '+%F %T') END $a rc=$? $(tail -1 $R/$a.out)"
  done
  echo "$(date '+%F %T') WAIT T-AMENDED"
  until [ -e $R/T-AMENDED ]; do sleep 60; done
  for a in t-fullren-r1 t-fullren-r2 t-full-r2; do
    echo "$(date '+%F %T') START $a"
    bash $R/twin-renew2.sh $a > $R/$a.out 2>&1; echo "$(date '+%F %T') END $a rc=$? $(tail -1 $R/$a.out)"
  done
  echo "$(date '+%F %T') RUN-CHAIN-DONE"
}
main "$@" >> <hdd>/nested/b5b2/ports/renew2/run-chain.log 2>&1
exit 0
