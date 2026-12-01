#!/bin/sh
# env5 control boot (nested lane, 2026-12-01): selcount.so's positive control alone, exactly 50 select() calls, so the
# plugin's count for a boot with no other natperl process must be 50 entries and 50 pselect6 ecalls.
S=$(cd "$(dirname "$0")" && pwd)
mkdir -p /tmp/nt && cp "$S/natperl" /tmp/nt/natperl && chmod 755 /tmp/nt/natperl || exit 1
/tmp/nt/natperl -e 'my $k = 0; for (1 .. 50) { select(undef, undef, undef, 0.001); $k++ } print "@@SEL-CONTROL calls=$k\n"'
