#!/bin/bash
# chain-twin.sh (nested lane, 2026-12-04): the stacked image's two twin replays, CF (kcf payload) then CS (kcs payload).
main() {
  local S=<hdd>/nested/b5b2/stack
  for x in "stk-cf cf pay-kcf-dcj" "stk-cs cs pay-kcs-dcj"; do
    set -- $x
    echo "$(date '+%F %T') START $1"
    bash $S/twin-stack.sh $1 $2 $S/$3 dcj > $S/$1.out 2>&1; echo "$(date '+%F %T') END $1 rc=$? $(tail -1 $S/$1.out)"
  done
  echo "$(date '+%F %T') TWIN-CHAIN-DONE"
}
main "$@" >> <hdd>/nested/b5b2/stack/chain-twin.log 2>&1
exit 0
