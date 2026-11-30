#!/bin/sh
# env4 v4 (T3Times v4: per-script fork count and wall time; the self-test also needs a fork) (nested lane, 2026-12-01; v2 found SPEC's perl ignores PERL5OPT, perl.c:2021): perlbench's test.pl with every test script a NATIVE natperl process, the shape of
# P1's Plain arm (scripts as plain Linux processes that can fork), on the twin. sw/perl passes -MT3Times on the command
# line, so each SCRIPT at exit logs its own CPU ticks and its waited-for descendants' (T3Times.pm v2, /proc/self/stat).
# Perls a script starts through $^X do not load it; their CPU is in the script's descendants' ticks. A self-test through
# natperl runs first and stops the stage unless a script logs one line with descendants' ticks above 0.
S=$(cd "$(dirname "$0")" && pwd)
mkdir -p /tmp/nt && { mountpoint -q /tmp/nt || mount -t tmpfs tmpfs /tmp/nt; } || exit 1
export PATH=/sbin:/usr/sbin:/bin:/usr/bin
echo "@@SPEC-STAGE 500.perlbench_r test arms=native-times commands=1 validations=0"
cd / && rm -rf /tmp/nt/sr /tmp/nt/sw /tmp/nt/lib && mkdir -p /tmp/nt/sr /tmp/nt/sw /tmp/nt/lib && cp -a "$S/in/." /tmp/nt/sr/ \
  && cp "$S/natperl" /tmp/nt/natperl && chmod 755 /tmp/nt/natperl && cp "$S/T3Times.pm" /tmp/nt/lib/ && cd /tmp/nt/sr || exit 1
printf '#!/bin/sh\nexec /tmp/nt/natperl -I/tmp/nt/lib -MT3Times "$@"\n' > /tmp/nt/sw/perl && chmod 755 /tmp/nt/sw/perl || exit 1
# self-test: a script that burns CPU and starts a perl child that burns more; both must be logged, the child at depth 2
: > /tmp/nt/times.log
/tmp/nt/sw/perl -e 'my $x = 0; $x += $_ for 1 .. 300000; my $o = `$^X -e "my \\\$y = 0; \\\$y += \\\$_ for 1 .. 600000; print 7"`; print "selftest child said $o\n"; exit 3'
st=$?
echo "@@T3-SELFTEST rc=$st lines: $(tr '\n' '|' < /tmp/nt/times.log)"
n1=$(grep -c '^T3T 1 ' /tmp/nt/times.log); ck=$(awk '/^T3T 1 /{print $7 + $8}' /tmp/nt/times.log); fk=$(awk '/^T3T 1 /{print $9}' /tmp/nt/times.log)
if [ "$st" != 3 ] || [ "$n1" != 1 ] || [ "${ck:-0}" -le 0 ] || [ "${fk:-0}" -le 0 ]; then echo "@@T3-SELFTEST FAIL"; echo "@@SPEC-DONE 500.perlbench_r test"; exit 1; fi
echo "@@T3-SELFTEST PASS"
: > /tmp/nt/times.log
p0=$(awk '/^processes/{print $2}' /proc/stat); u0=$(cut -d' ' -f1 /proc/uptime)
/tmp/nt/natperl -I. -I./lib -e '$^X="../sw/perl"; do "./test.pl"; die $@ if $@' > test.out 2>> test.err
rc=$?
u1=$(cut -d' ' -f1 /proc/uptime); p1=$(awk '/^processes/{print $2}' /proc/stat)
echo "@@SPEC-END 0 run native-times 0 rc=$rc up0=$u0 up1=$u1 processes=$((p1 - p0))"
echo "@@T3-TESTOUT $(sha256sum test.out | cut -c1-16) $(wc -c < test.out) B; lines $(grep -c . test.out); not-ok $(grep -c -v ' ok$' test.out)"
for f in times.log; do echo "@@SPEC-FILE native-times $f"; gzip -9c /tmp/nt/$f | base64; echo "@@SPEC-FILE-END"; done
for f in test.out test.err; do echo "@@SPEC-FILE native-times $f"; gzip -9c $f | base64; echo "@@SPEC-FILE-END"; done
cd / && rm -rf /tmp/nt/sr
echo "@@SPEC-DONE 500.perlbench_r test"
