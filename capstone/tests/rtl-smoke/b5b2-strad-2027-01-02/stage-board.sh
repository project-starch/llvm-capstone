#!/bin/sh
# straddle reproducer stage (compiler lane, 2027-01-02; runtime's request): bin/native/strad in every mode, a fresh exec per
# run (so every cold entry takes a real page fault). Order: the controls that must return first (broken must FAIL the
# check on every run: rc 3), the suspected shape (cold, then warm whose pass 1 is cold) last.
# Per run: @@STRAD-RC <mode> <i> rc=<rc>; rc 0 = every unit passed, 3 = the in-caller check fired (STRAD-FAIL lines say
# which unit and what), anything else = the process died (a trap: the kernel's line names the pc; unit = (pc - base)/0x20000).
# Per mode: @@STRAD-TOTAL <mode> runs=N rc0=a rc3=b other=c unit_fails=d.
S=$(cd "$(dirname "$0")" && pwd)
mkdir -p /tmp/nt && { mountpoint -q /tmp/nt || mount -t tmpfs tmpfs /tmp/nt; } || exit 1
cp "$S/bin/native/strad" /tmp/nt/strad && chmod 755 /tmp/nt/strad || exit 1
# a domain may not run with cwd / (sublet resource.h: "a whole-filesystem cwd is not a useful confinement grant"),
# and the kit init starts a stage in /; the SPEC stages cd into /tmp/nt/sr likewise
rm -rf /tmp/nt/sr && mkdir -p /tmp/nt/sr && cd /tmp/nt/sr || exit 1
echo "@@STRAD-STAGE $(sha256sum /tmp/nt/strad | cut -c1-16)"
for mr in broken:${STRAD_RB:-3} atouch:${STRAD_RA:-30} sib:${STRAD_RS:-30} plain:${STRAD_RP:-30} cold:${STRAD_RC:-100} warm:${STRAD_RW:-10}; do
  m=${mr%%:*} r=${mr#*:} i=0 a=0 b=0 c=0 d=0
  while [ $i -lt $r ]; do i=$((i+1))
    /tmp/nt/strad $m > /tmp/nt/out 2>&1; rc=$?
    cat /tmp/nt/out; f=$(grep -c '^STRAD-FAIL' /tmp/nt/out); d=$((d+f))
    case $rc in 0) a=$((a+1));; 3) b=$((b+1));; *) c=$((c+1));; esac
    echo "@@STRAD-RC $m $i rc=$rc"
  done
  echo "@@STRAD-TOTAL $m runs=$r rc0=$a rc3=$b other=$c unit_fails=$d"
done
echo "@@STRAD-STAGE-END"
