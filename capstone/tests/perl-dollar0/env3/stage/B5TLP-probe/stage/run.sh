#!/bin/sh
# env3 stage: pdom's image running probe2.pl from a stage's run.sh, as B5TLP runs perl (init's `bounded 14400 sh
# run.sh`, the stage's two exports, a tmpfs work directory)
S=$(cd "$(dirname "$0")" && pwd)
mkdir -p /tmp/nt && { mountpoint -q /tmp/nt || mount -t tmpfs tmpfs /tmp/nt; } || exit 1
export CAPSTONE_VM_STATS=1
export PATH=/sbin:/usr/sbin:/bin:/usr/bin
rm -rf /tmp/nt/pr && mkdir -p /tmp/nt/pr && cp /probes/pdom.dom /tmp/nt/pr/x.dom && cd /tmp/nt/pr || exit 1
./x.dom /probe2.pl domain-stage
echo "@@PROBE-STAGE rc=$?"
