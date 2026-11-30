# T3Times v2 (nested lane, 2026-12-01, env4): loaded into every perl a test script starts, through PERL5OPT. At exit
# each perl appends one line to /tmp/nt/times.log: depth (1 = a test script started by the harness), pid, ppid, and
# from /proc/self/stat its own user and system ticks and those of its waited-for descendants, then $0. v1 called
# times(), which SPEC's perl does not implement ("times not implemented"), so it logged nothing. It changes no output
# and restores $? and $!.
package T3Times;
my $d;
BEGIN { $d = ($ENV{T3_DEPTH} || 0) + 1; $ENV{T3_DEPTH} = $d }
sub ticks {
    open my $f, '<', "/proc/$$/stat" or return (-1, -1, -1, -1);
    my $s = <$f>; close $f;
    $s =~ s/^.*\) //s;
    my @f = split ' ', $s;          # $f[0] is field 3 (state); utime is field 14
    return @f[11, 12, 13, 14];
}
END {
    local ($?, $!);
    my @t = ticks();
    if (open my $f, '>>', '/tmp/nt/times.log') {
        printf $f "T3T %d %d %d %d %d %d %d %s\n", $d, $$, getppid(), @t, $0;
        close $f;
    }
}
1;
