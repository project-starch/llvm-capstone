# T3Times (nested lane, 2026-12-01, env4): loaded into every perl through PERL5OPT. At exit each perl appends one line
# to /tmp/nt/times.log: depth (1 = a test script started by the harness), pid, ppid, its own user/sys CPU seconds and
# those of its waited-for descendants (times()), and $0. It changes no output and restores $? and $!.
package T3Times;
my $d;
BEGIN { $d = ($ENV{T3_DEPTH} || 0) + 1; $ENV{T3_DEPTH} = $d }
END {
    local ($?, $!);
    my @t = times;
    if (open my $f, '>>', '/tmp/nt/times.log') {
        printf $f "T3T %d %d %d %.2f %.2f %.2f %.2f %s\n", $d, $$, getppid(), @t, $0;
        close $f;
    }
}
1;
