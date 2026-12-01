#!/bin/sh
# env5 (nested lane, 2026-12-01): env4's native test.pl (every script a natperl process, PATH exported) without T3Times,
# for selcount.so: how many select() calls, each one pselect6, test.pl's scripts make natively. A 50-call control first.
S=$(cd "$(dirname "$0")" && pwd)
mkdir -p /tmp/nt && { mountpoint -q /tmp/nt || mount -t tmpfs tmpfs /tmp/nt; } || exit 1
export PATH=/sbin:/usr/sbin:/bin:/usr/bin
echo "@@SPEC-STAGE 500.perlbench_r test arms=native-times commands=1 validations=0"
cd / && rm -rf /tmp/nt/sr /tmp/nt/sw && mkdir -p /tmp/nt/sr /tmp/nt/sw && cp -a "$S/in/." /tmp/nt/sr/ \
  && cp "$S/natperl" /tmp/nt/natperl && chmod 755 /tmp/nt/natperl && cd /tmp/nt/sr || exit 1
printf '#!/bin/sh\nexec /tmp/nt/natperl "$@"\n' > /tmp/nt/sw/perl && chmod 755 /tmp/nt/sw/perl || exit 1
# the plugin's positive control: exactly 50 select() calls with a 1 ms timeout, each a pselect6 (selcount.c)
/tmp/nt/natperl -e 'my $k = 0; for (1 .. 50) { select(undef, undef, undef, 0.001); $k++ } print "@@SEL-CONTROL calls=$k\n"'
p0=$(awk '/^processes/{print $2}' /proc/stat); u0=$(cut -d' ' -f1 /proc/uptime)
/tmp/nt/natperl -I. -I./lib -e '$^X="../sw/perl"; do "./test.pl"; die $@ if $@' > test.out 2>> test.err
rc=$?
u1=$(cut -d' ' -f1 /proc/uptime); p1=$(awk '/^processes/{print $2}' /proc/stat)
echo "@@SPEC-END 0 run native-times 0 rc=$rc up0=$u0 up1=$u1 processes=$((p1 - p0))"
echo "@@T3-TESTOUT $(sha256sum test.out | cut -c1-16) $(wc -c < test.out) B; lines $(grep -c . test.out); not-ok $(grep -c -v ' ok$' test.out)"
for f in test.out test.err; do echo "@@SPEC-FILE native-times $f"; gzip -9c $f | base64; echo "@@SPEC-FILE-END"; done
cd / && rm -rf /tmp/nt/sr
echo "@@SPEC-DONE 500.perlbench_r test"
