# T3Times v5 (nested lane, 2026-12-01, env4; v5: every read under local $/ = "\n", since a script that changes $/
# (run/switch0.t's -0, the io/ layer tests) made v4 read -1): loaded into every test script by sw/perl's command line (-MT3Times). At
# exit each perl appends one line to /tmp/nt/times.log:
#   T3T depth pid ppid utime stime cutime cstime forks wall $0
# depth 1 = a test script; ticks from /proc/self/stat (100 per second); forks = the system's /proc/stat "processes"
# counter at exit minus at load (the scripts run one at a time, so it counts the forks of the script's process tree,
# plus init's 120 s ticker if it fires inside); wall = /proc/uptime at exit minus at load, in centiseconds.
# v3 had no fork count and no wall time; SPEC's perl has no times() and no getppid, so only open, printf and split are
# used. It changes no output and restores $? and $!.
package T3Times;
my ($d, $p0, $u0);
sub procs { local $/ = "\n"; open my $f, '<', '/proc/stat' or return -1; while (my $l = <$f>) { return (split ' ', $l)[1] if $l =~ /^processes / } -1 }
sub up { local $/ = "\n"; open my $f, '<', '/proc/uptime' or return -1; my $l = <$f>; close $f; my ($a) = split ' ', $l; $a }
BEGIN { $d = ($ENV{T3_DEPTH} || 0) + 1; $ENV{T3_DEPTH} = $d; $p0 = procs(); $u0 = up() }
sub ticks {
    local $/ = "\n";
    open my $f, '<', "/proc/$$/stat" or return (-1, -1, -1, -1, -1);
    my $s = <$f>; close $f;
    $s =~ s/^.*\) //s;
    my @f = split ' ', $s;           # $f[0] is field 3 (state); utime is field 14
    return @f[1, 11, 12, 13, 14];    # ppid (field 4), utime, stime, cutime, cstime
}
END {
    local ($?, $!);
    my @t = ticks();
    my $forks = procs() - $p0;
    my $wall = int((up() - $u0) * 100 + 0.5);
    if (open my $f, '>>', '/tmp/nt/times.log') {
        printf $f "T3T %d %d %d %d %d %d %d %d %d %s\n", $d, $$, @t, $forks, $wall, $0;
        close $f;
    }
}
1;
