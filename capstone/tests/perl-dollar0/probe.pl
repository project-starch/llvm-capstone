# probe.pl WHO (nested lane, 2026-11-30): what op/sselect.t tests 13-14 and perf/taint.t / comp/opsubs.t depend on, as
# one perl sees it: $ENV{PATH}, and whether a 3 s select / sleep / external sleep advances time() and /proc/uptime.
$| = 1;
my $w = $ARGV[0] // '?';
sub up { open my $f, '<', '/proc/uptime' or return -1; my $l = <$f>; close $f; (split ' ', $l)[0] }
sub rep { my ($what, $t0, $u0, $x) = @_; printf "PROBE %s %s %s time-diff=%d uptime-diff=%.2f\n", $w, $what, $x, time - $t0, up() - $u0 }
print "PROBE $w PATH=", (defined $ENV{PATH} ? "[$ENV{PATH}]" : 'undef'), " time=", time, "\n";
my ($t0, $u0) = (time, up()); my $n = select(undef, undef, undef, 3); my $e = $! + 0; rep('select(u,u,u,3)', $t0, $u0, "n=$n errno=$e");
my $em = ''; vec($em, 0, 1) = 0;
($t0, $u0) = (time, up()); $n = select($em, undef, undef, 3); $e = $! + 0; rep('select($e,u,u,3)', $t0, $u0, "n=$n errno=$e");
($t0, $u0) = (time, up()); my $s = sleep 3; rep('sleep(3)', $t0, $u0, "ret=$s");
($t0, $u0) = (time, up()); system('/bin/sleep', '3'); rep('/bin/sleep 3', $t0, $u0, "rc=$?");
print "PROBE $w END\n";
