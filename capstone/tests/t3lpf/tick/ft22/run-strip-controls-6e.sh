#!/bin/bash
# Amendment 6e's control over every ft22/ft22B capture read so far, plus board 1's 6d ft22B (positive) and board 3's
# first ft22B (transport loss, must stay NO READING). Three at a time, on CPUs 16-31.
F=<hdd>/capstone/nested/t3lpf/ft22read; R=<hdd>/capstone/vkc/run; Z=$F/strip6e
mkdir -p $Z
run1() { local c=$1 o=$2 t=$3; taskset -c 16-31 bash $F/strip-control.sh $R/$c-01-TK-SC-LPF-$t $Z/$c $o > $Z/$c.out 2>&1; echo "$c rc=$? $(tail -n +1 $Z/$c.out | command grep -a 'READINGS\|strip rc' | tr '\n' ' ')"; }
L="b3-FT22-20261226:S:ft22 b3-FT22b-20261227:S:ft22 b1-FT22c-20261227:S:ft22 b2-FT22c-20261227:S:ft22 b1-FT22B-20261227:B:ft22B b2-FT22B-20261227:B:ft22B b3-FT22Br-20261228:B:ft22B b2-FT22dB-20261228:B:ft22B b1-FT22dB-20261228:B:ft22B b3-FT22B-20261227:B:ft22B"
n=0; for e in $L; do IFS=: read c o t <<< "$e"; run1 $c $o $t & n=$((n+1)); [ $((n % 3)) -eq 0 ] && wait; done; wait
echo "ALL DONE $(date -u +%FT%TZ)"
