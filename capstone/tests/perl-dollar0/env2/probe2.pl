# probe2.pl WHO (nested lane, 2026-12-01): does a child started by system(), a backtick, a pipe open or fork run, and
# does the parent get its status? Each child leaves a file; the file is read at once and again after the parent waits.
$| = 1;
my $w = $ARGV[0] // '?';
sub up { open my $f, '<', '/proc/uptime' or return -1; my $l = <$f>; close $f; (split ' ', $l)[0] }
sub slurp { open my $f, '<', $_[0] or return 'ABSENT'; local $/; my $s = <$f> // ''; close $f; $s =~ s/\n+\z//; "[$s]" }
unlink "/tmp/m-$w", "/tmp/z-$w", "/tmp/f-$w";
my $u0 = up(); my $r = system("/bin/sh -c 'echo X > /tmp/m-$w'");
printf "CHILD %s sh-write ret=%d status=%d up-diff=%.2f file-now=%s\n", $w, $r, $?, up() - $u0, slurp("/tmp/m-$w");
my $y = `echo Y`; my $st = $?; chomp $y; print "CHILD $w backtick out=[$y] status=$st\n";
system('/bin/false'); print "CHILD $w /bin/false status=$?\n";
system('/bin/sh', '-c', 'exit 7'); print "CHILD $w sh-exit-7 status=$?\n";
$u0 = up(); system("/bin/sh -c 'sleep 2; echo Z > /tmp/z-$w'"); my $s4 = $?; my $d = up() - $u0; my $now = slurp("/tmp/z-$w");
sleep 4; printf "CHILD %s sh-sleep2-write status=%d up-diff=%.2f file-now=%s file-after-4s=%s\n", $w, $s4, $d, $now, slurp("/tmp/z-$w");
system('/nonexistent-probe'); print "CHILD $w nonexistent status=$? errno=", $! + 0, "\n";
my $pl = 'no-open'; if (open my $p, '-|', '/bin/echo', 'P') { local $/; $pl = <$p> // ''; $pl =~ s/\n+\z//; close $p; $pl = "[$pl] status=$?" }
print "CHILD $w pipe-open $pl\n";
my $pid = fork;
if (defined $pid && $pid == 0) { open my $f, '>', "/tmp/f-$w"; print $f "F\n"; close $f; exit 9 }
my $wp = defined $pid ? waitpid($pid, 0) : -2;
sleep 1;
print "CHILD $w fork pid=", (defined $pid ? ($pid > 0 ? 'positive' : $pid) : 'undef'), " waitpid=",
  (defined $pid && $wp == $pid ? 'the-pid' : $wp), " status=$? file=", slurp("/tmp/f-$w"), "\n";
print "CHILD $w END\n";
