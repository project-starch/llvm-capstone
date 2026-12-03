# The trap-route integration log (from the external collaborator's trap/eval series)

Moved here unchanged from that series' capstone/docs/state/current-next-step.md additions when the series merged
into dev (2026-12-03); dev's state doc kept its own text.

## Trap-route mapping integration

Apply `series.s6-mappings` after the kernel base series. Supply the handle-slot
resolver and tagged mapping return helper, then run the trap-mode mapping
contracts. Reconcile the loader stream's grant-slot output with the block
structure now shared by the table and mapping code.
[Interfaces and current verification](../design/sublet-mappings.md).

## Complete the trap futex lifetime contract

The integrated thread smoke and stale futex access checks pass on kernel
`2443072aa6b` with the corrected libc startup. Complete lifetime-aware wake
counting before claiming plan v5 step 8 complete. Requeue races, revocation
while blocked and fatal-signal exit remain untested.
[Verified cases and reproduction](../../kernel/tests/threads/README.md).

## Continue trap libc qualification

The integrated kernel `2443072aa6b` runs the write/mapping, setjmp and
signal-registration probes successfully with the rebuilt libc on
`trap/s5-libc-int`. Preserve the [stack and syscall contract](../../ports/musl-capstone/tests/trap/README.md)
and the existing thread runtime when integrating this commit. Run the thread
smoke after the step 8 kernel fragment is integrated. Caught signals and epoll
side tables remain later work. Registration success does not establish caught
signal delivery.

## RTL implementation from the rebased native branch

The developer entry is the [RTL handoff](../plans/native-task-rtl-handoff.md).
Use `native/linux-task-integration`, now based on dev `c9611344eeb7`, and its
exact QEMU pin. Keep the reviewed hardware contract separate from kernel-only
performance experiments. First resolve lifetime-table collection, timer escape
and raw-cargo interrupt handling; implement the contract gates before FPGA
benchmarking. The complete ten-entry SPEC rerun now passes on the rebased kernel:
22 original invocations, four image validators and 25 official comparisons.
[Current full-suite record](../../runtime/virtual/tests/native-task/spec-rebase-qualification.json).
Proceed with RTL contract gates; hardware acceptance remains separate.

The [rebase record](../../runtime/virtual/tests/native-task/rebase-qualification.json)
identifies the current bounded checks. Preserve the archived pre-rebase source
for all previous performance comparisons. The anonymous-read experiment stays
off; the residency-scan investigation below remains independent follow-up work.

## GCC follow-up: reduce memory-management amplification

The current matched phase comparison locates 71.47% of extra GCC attempts in the
kernel, with do_mmap entries 118 versus 281 during compilation and materially
more fault and page-release work. The phase attribution milestone is complete.
[Evidence](../../runtime/virtual/tests/native-task/gcc-current-plain-attribution.json).

Mapping-size and request-caller diagnostics now show 2.69x cumulative mapping
bytes, including 195 line-note arrays doubled from 3,200 to 6,400 bytes and 65
pointer tables doubled from 2,048 to 4,096 bytes. Separate fault-ahead and
validated-VMA controls save only 0.269% and 0.984% total attempts respectively.
[Mechanism evidence](../../runtime/virtual/tests/native-task/gcc-memory-mechanisms.json).

The unread production arena-ID xarray has now been removed and qualified with
unchanged GCC/musl binaries: total attempts -0.757%, kernel -1.435%, all 82 race
scenarios and their negative controls pass. [Evidence](../../runtime/virtual/tests/native-task/arena-index-qualification.json).
Unpinned page/frame storage has now also been removed, with mode-correct touch
and unwind paths: incremental total attempts -0.783%, kernel -1.493%. Four GCC
outputs, integration and both race groups pass in 156.6s.
[Evidence](../../runtime/virtual/tests/native-task/arena-arrays-qualification.json).
The actual-access read-fault experiment is implemented as `2ae1682c54c9`, default
off. On identical binaries it saves about 41% of whole-invocation attempts for
fresh reads without fault-ahead, but adds 29% for read-then-write. With adaptive
fault-ahead the latter takes 2.92x the baseline work. GCC regresses by 1.617%
without ahead and 1.936% with ahead64; keep the option off.
[Verified controls and qualification](../../runtime/virtual/tests/native-task/access-fault-experiment.json).

Next isolate repeated residency scans in adaptive fault-ahead. In the read-write
fixture with actual-access reads, `next_resident` grows from 272 flat attempts
without ahead to 1,633,236 with ahead64. Its PTE-presence predicate treats a
shared zero-page mapping as resident even though a later store needs COW, and
stream advancement scans up to 64 present pages again after faults. Investigate
bounded scanning or access-aware readiness, separately from the access-policy
switch. Preserve Linux permission/COW decisions, locks, arena lifetime, repeat
bounds and checked-copy holds; do not change GCC or musl to fit the benchmark.

Use the existing read/write/read-write/tag-first fixtures, both fast-helper
settings and unchanged GCC in fresh ABBA guests. Preserve the default-policy
control. Verified IO and both 41-case race groups pass with the experiment on;
each group observes all 17 deliberate controls. Feedback gates took 174s and
133s, each below 300s. Long boot arguments previously truncated silently: keep
the new 512-byte limit check and guest setting readback in every comparison.
Full SPEC, multi-hart and FPGA qualification remain outside this experiment.
[Invariants and experimental order](../plans/2026-11-03-boundary-north-star.md#7-current-kernel-runtime-study-2026-11-08).
Full direct-trap integration and dead-namespace teardown require separate
architectural proofs; neither is a free cleanup.
The checked-string candidate below remains relevant to metadata-heavy workloads,
not a demonstrated major GCC win.

## Native basic clock transport qualified

Feature 256 routes clock_gettime through the existing generic checked register
dispatcher. Only CLOCK_REALTIME and CLOCK_MONOTONIC are supported; provider semantics,
launch tick rate and owner/epoch/output-authority checks are unchanged. No
clock-specific fast handler was added.
Every admitted direct operation completes once; errors never trigger replay.
Enable `capstone_vm.native_clock=1` together with `native_io=1` and a rebuilt
SDK/application. The new feature defaults off; old SDKs disable direct routing
on unknown feature bits. No ISA change is required.

Qualification is restricted to the initial time namespace: the inherited provider
lacks the monotonic namespace offset. Output authority is checked before clock ID,
so a bad ID combined with bad output yields EFAULT. These differences from Linux
are not changed by this transport migration. Actual copy faults need not be atomic.

SQLite moves 65 calls from exchange to registers. With previous native
features enabled in both arms, two samples per arm in A-B-B-A order reduce
kernel instruction attempts by 0.117% and total attempts by
0.089%. All 32 reference phases match in every run.
The build/file/SQLite/regression/GCC gate passes in 258.0s;
combined-feature IO and reversed measurements pass in 105.0s.
Each gate has one 300-second deadline.
[Exact evidence and limitations](../../runtime/virtual/tests/native-task/native-clock-qualification.json).

Runtime and negative tests were implemented in parallel and independently reviewed.
This is not a new full-SPEC or FPGA qualification. 37 exchange calls remain
in this SQLite census. Next measure pathname byte counts and repeated checked-copy
setup, then prototype a bounded checked-string operation. Clock namespace/error-order
corrections and bounded vectors remain separate work.

## Native confined pathname services qualified

Feature 128 routes openat/unlinkat directly. Both transports retain the confined
resolver, Linux permission checks and fd publication. Checked bytewise snapshots stop at
the first NUL. Nonzero unlink flags use generic register dispatch before admission,
retaining AT_REMOVEDIR behavior.
Every admitted direct operation completes once; errors never trigger replay.
Enable `capstone_vm.native_path=1` together with `native_io=1` and a rebuilt
SDK/application. The new feature defaults off; old SDKs disable direct routing
on unknown feature bits. No ISA change is required.

SQLite moves 69 calls from exchange to registers. With previous native
features enabled in both arms, two samples per arm in A-B-B-A order reduce
kernel instruction attempts by 0.351% and total attempts by
0.207%. All 32 reference phases match in every run.
The build/file/SQLite/regression/GCC gate passes in 212.9s;
combined-feature IO and reversed measurements pass in 88.3s.
Each gate has one 300-second deadline.
[Exact evidence and limitations](../../runtime/virtual/tests/native-task/native-path-qualification.json).

Runtime and negative tests were implemented in parallel and independently reviewed.
This is not a new full-SPEC or FPGA qualification. 102 exchange calls remain
in this SQLite census. Next measure pathname byte counts and repeated checked-copy
setup, then prototype a bounded checked-string operation. Clock_gettime and bounded
vectors remain separate candidates; arbitrary iovec import remains unresolved.

## Next milestone: bounded checked-string snapshots

Measure pathname byte counts and checked-copy setup separately before claiming
that the aggregate copy/lock profile belongs to strings. Then add a conservative
string operation to the checked-copy engine using the existing callbacks: one mapping
hold per snapshot, bounded exclusion windows (initial candidate: 64 bytes),
exact one-byte authorization immediately before each load, and immediate stop
at NUL. Keep drain/leave on every exit and release the hold on all paths.
Fault resolution must happen outside exclusion and reauthenticate the original
capref before retry; preserve the non-progress retry limit. Never infer rights
from the scalar address or require authority beyond the terminating NUL.

Use the shared native stat/PATH snapshot helper first. This requires no new ISA;
it is not implemented or qualified yet. Keep generic-dispatch adoption separate.
Focused tests must cover exact bounds, page-edge NUL with inaccessible next byte,
missing NUL, read rights, forged/stale references, retirement and unmapping during
fault resolution/between windows. Existing negative race controls must still
catch missing rechecks, exclusion, holds and destructive prefaulting. Counter
assertions should prove bounded windows and one hold/release; matched SQLite
runs establish savings. Keep each build/test feedback gate below 300 seconds.

The clock transport migration is now qualified above. Its namespace and
error-order semantics remain separate correction work. Bounded register vectors
remain a separate design; arbitrary nested iovec capability import is not
provided by byte-copying the array.

## Native descriptor close qualified

Feature 64 routes close directly. Both transports share close_fd with grant revocation,
POSIX lock cleanup and restart-to-EINTR normalization. An authorized held-file reference
survives through close; descriptor reuse receives a fresh grant.
Every admitted direct operation completes once; errors never trigger replay.
Enable `capstone_vm.native_close=1` together with `native_io=1` and a rebuilt
SDK/application. The new feature defaults off; old SDKs disable direct routing
on unknown feature bits. No ISA change is required.

SQLite moves 45 calls from exchange to registers. With previous native
features enabled in both arms, two samples per arm in A-B-B-A order reduce
kernel instruction attempts by 0.164% and total attempts by
0.096%. All 32 reference phases match in every run.
The build/file/SQLite/regression/GCC gate passes in 212.1s;
combined-feature IO and reversed measurements pass in 88.0s.
Each gate has one 300-second deadline.
[Exact evidence and limitations](../../runtime/virtual/tests/native-task/native-close-qualification.json).

Runtime and negative tests were implemented in parallel and independently reviewed.
This is not a new full-SPEC or FPGA qualification. 171 exchange calls remain
in this SQLite census. Next qualify confined openat/unlinkat migration.

## Native scalar file services qualified

Feature `CAPSTONE_LAUNCH_NATIVE_FD` (16) routes exactly `fsync`, `fdatasync`,
`ftruncate`, `fchmod` and `fchown` through the register ABI. Both transports
share one held-file Linux provider, preserving VFS/LSM checks, signed truncate
lengths, uid/gid -1 sentinels and restart normalization. Scalar shape, fd grants
and once-only epoch admission precede effects. Close/fcntl/dup are separate.
Enable `capstone_vm.native_fd=1` with `capstone_vm.native_io=1` and a rebuilt
SDK/application. It defaults off; old SDKs disable direct routes for unknown
feature bits. Full measured configuration also enables locks/stat/seek.

SQLite moves 88 fsync and 22 fchown calls out of exchange. Two samples per arm
in A-B-B-A order reduce kernel instruction attempts by 0.39% and total
attempts by 0.23%, with all 32 reference phases matching in each run.
This is a small incremental gain with the other native features already on.
Build, expanded file tests, SQLite, regressions and original GCC comparison pass
in 211.4s; combined-feature IO and reversed measurements pass in
87.7s, each under one 300-second deadline.
[Exact evidence and limitations](../../runtime/virtual/tests/native-task/native-fd-qualification.json).

Runtime implementation and negative tests were developed independently in an
isolated worktree, then reviewed and integrated; QEMU runs remained serial.
The 35 new raw checks include rejected mutation preservation. No ISA change,
new full-SPEC verdict, crash-durability or non-root permission claim is made.

There are 216 remaining exchange calls in this SQLite census: clock_gettime 65,
openat 46, close 45, writev 34, unlinkat 23 and three single calls. Next candidates
are close and confined pathname services. Keep vector work independent: the
virtual provider lacks production nested-capability import for arbitrary iovecs;
a bounded register-vector ABI is a proposal, not implemented support.

## Native seek qualified

Musl routes `lseek` directly when launch advertises `CAPSTONE_LAUNCH_NATIVE_SEEK`.
Both transports use one held-file helper preserving Linux's shared file-position
lock. The handler admits each epoch once, enforces fd grants and scalar register
shape, rejects oversized whence values before narrowing, and normalizes internal
restart errors to EINTR. It has no request-buffer snapshot or copy workspace.
Enable `capstone_vm.native_seek=1` with `capstone_vm.native_io=1` and a rebuilt
SDK/application; the new feature defaults off. Unknown bits disable direct
routing in older SDKs, so preserve their old feature mask when needed.

SQLite moves all 2,283 seek calls to registers. With locks and stat enabled in
both arms, two samples per arm in A-B-B-A order reduce kernel instruction
attempts by 7.37% and total attempts by 4.53%. Every run matches
all 32 reference phases. Build, file/negative tests, SQLite, regressions and
original GCC comparator pass in 210.7s; combined-feature I/O and reverse-order
measurements pass in 96.6s. Each gate has one 300-second deadline.
[Exact evidence and limitations](../../runtime/virtual/tests/native-task/native-seek-qualification.json).

No ISA/QEMU changes or new full-SPEC/FPGA qualification. The independent review's
restart parity fix is included; restarting device callbacks were not injected.
Only 326 exchange calls remain in this SQLite census. Next implement the
independently reviewed scalar-fd group (sync, truncate, chmod/chown); close and
vectors remain separate migrations. Direct arbitrary iovecs lack production
nested-capability import, so do not merely redirect libc readv/writev.

## Native file metadata qualified

The native-I/O SDK now routes `newfstatat` and `fstat` through tagged registers
when launch advertises `CAPSTONE_LAUNCH_NATIVE_STAT`. A specialised handler
avoids the exchange round and generic request snapshot; both transports share
one confined Linux path/stat provider and the existing 128-byte stat conversion.
Pathnames are snapshotted byte by byte through checked accesses up to the first
NUL, preserving tightly bounded strings. Output rights, owner/lifetime checks,
fd grants and the existing supported flags/path policy remain enforced.

Enable `capstone_vm.native_stat=1` with `capstone_vm.native_io=1` and a rebuilt
SDK/application. The new flag defaults off. The specialised path uses the
existing `native_fast=1` default; the checked generic register route remains
available with fast dispatch disabled. Older SDKs disable direct routing for
unknown feature bits, so do not enable this feature for pinned older SDKs when
preserving their direct-I/O/lock performance matters.

SQLite speedtest1 size 1 moves 2,922 newfstatat and 1,463 fstat calls to registers.
With native locks enabled in both arms, two samples per arm in A-B-B-A order
reduce mean kernel instruction attempts by 15.36% and total attempts
by 10.50%. Every diagnostic/profile run matches all 32 reference phases.
Build, metadata/lock tests, SQLite, regressions and original GCC comparison pass
in 205.9s; the combined-feature I/O gate and reversed measurement repeat
pass in 90.6s. Each gate has one 300-second deadline.
[Exact evidence and limitations](../../runtime/virtual/tests/native-task/native-stat-qualification.json).

No ISA or QEMU change is required. These are incremental QEMU instruction
results, not FPGA timings or a new full-SPEC verdict. Exchange compatibility
remains. Next candidate: scalar `lseek`, still 2,283 exchange calls in SQLite.

## Native POSIX lock path qualified

Musl now sends F_GETLK/F_SETLK/F_SETLKW directly through the register ABI
when launch advertises `CAPSTONE_LAUNCH_NATIVE_LOCKS`. The specialised service
uses the existing checked-copy/owner helper and Linux POSIX lock helper,
without an exchange round or generic request snapshot. Input/output authority,
fd grants, epoch admission and Linux contention semantics remain enforced.
Enable `capstone_vm.native_locks=1` together with `capstone_vm.native_io=1`;
the new switch is default off. The specialised path uses `native_fast=1`
(the existing default); with it disabled, the checked generic register path
remains available. Rebuild the native-I/O SDK and relink applications to use it.

SQLite speedtest1 size 1 moves all 5,862 lock calls from exchange to register
routing. Two samples per arm, using the same binary and kernel in A-B-B-A
order, reduce mean kernel instruction attempts by 18.12% and total
attempts by 12.39%; every run matches all 32 reference phases.
The combined build, lock tests, SQLite, regressions and original GCC comparator
gate passes in 210.8s. The new-I/O-feature test and reverse-order
measurement repeat pass in 92.2s, each gate under 300 seconds.
[Exact inputs, counts and limitations](../../runtime/virtual/tests/native-task/native-locks-qualification.json).

This is a QEMU instruction result, not hardware timing or a full-SPEC verdict.
No ISA or QEMU changes are required. Exchange compatibility remains; next
consider metadata calls (`newfstatat`/`fstat`) using the same bounded workflow.
Older launch decoders disable direct routing on unknown feature bits; they
do not reject the whole program. Keep the new feature off for pinned older
SDKs when preserving their direct-I/O performance matters.

## Native broker census: next migration candidate

On the session-teardown kernel, SQLite speedtest1 size 1 passes all 32
reference phases in each of two fresh guests: a route census and a separate
untraced instruction profile. The combined gate takes 37.7 seconds under a
300-second deadline. No runtime or ABI changes are included.
[Measured inputs and results](../../runtime/virtual/tests/native-task/native-broker-census.json).

Remaining exchange calls include 5,862 POSIX file-lock requests, 2,922
newfstatat calls, 2,283 lseek calls and 1,463 fstat calls. The untraced profile
counts 352,883,780 kernel instruction attempts; cv_copy_check accounts for
10.25%, cu_copy for 6.26%, and ns_dispatch_request for 6.17% of those attempts.
These are flat symbol costs, not inclusive costs per syscall family or FPGA
cycles. A single run is a baseline, not a speedup result.

Next migrate POSIX file locking end to end: musl marshalling and the native
kernel service, preserving capability permissions, fd policy and Linux lock
semantics. Compare matched old/new SQLite binaries and negative lock tests
within bounded gates. Resolve feature negotiation first: current launch
parsing accepts exactly feature mask 1, so adding a bit unconditionally would
disable direct routing in existing binaries. Remove exchange handlers only after callers have
migrated; the broker has not yet been removed.

## Native session teardown encapsulated

Final session cleanup now lives beside session creation in
`native_session_destroy()`. The loader delegates the same three frees in the
same order; constructor failure unwind and task ownership are unchanged.
The incremental build, both I/O dispatch settings, task/kill, resource policy,
directory/dup/time, spawn and original GCC comparator gate passes in 104.0s
under one 300-second deadline. Adapter text/data/BSS sizes are unchanged.
[Qualification](../../runtime/virtual/tests/native-task/session-teardown-qualification.json).

This is a responsibility cleanup, not a performance optimization. Existing
negative admission tests cover policy failure on a partially initialized
context; they do not inject session allocation failures or prove leak absence.
No new full-SPEC or race-profile verdict is transferred from earlier kernels.
Keep future lifecycle or allocation-policy changes separate and use bounded
gates; the final-only destructor is not a reusable session reset API.

## Native generic copy workspace reuse qualified

`native_copy()` now reuses its session's existing kmalloc-backed copy workspace,
retaining both native-owner and Linux task-ownership checks. The checked-copy
engine, fault handling, mapping holds and other copy callers are unchanged.
Build, both ABI/fast settings, resource/spawn gates, original GCC comparison
and matched instruction measurements pass in 163.4s under one 300-second
budget. A separate 52.2s race gate passes 164 scenarios: pipe and file,
both fast settings, with safe and deliberately broken controls.
[Qualification](../../runtime/virtual/tests/native-task/copy-reuse-qualification.json).

Against the preceding authorization-reuse kernel, the fixed 1 MiB/4 KiB copy
loop uses 1.97% fewer kernel attempts in exchange and
2.53% fewer in generic direct mode. Fast direct remains a control.
These are workload-specific QEMU counts, not a GCC or FPGA speedup.
Keep any session teardown encapsulation or broader scratch reuse as a separate
change with its own ownership proof and bounded gate. Flat tables remain intact.

## Native authorization scratch reuse qualified

The generic capability preflight now reuses the existing kzalloc-backed native
context workspace through one offset-aware helper shared with the fast path.
Ownership checks and the checked-access protocol remain unchanged. The final
kernel's incremental build, both fast settings and ABIs, resource/spawn gates,
original GCC comparator and matched instruction measurements pass together in
160.6 seconds under one 300-second deadline. A separate 25.2-second
race gate passes 41 pipe and 41 regular-file scenarios, including negative controls.
[Qualification and measurements](../../runtime/virtual/tests/native-task/authorization-reuse-qualification.json).

For the fixed 1 MiB copy in 4 KiB chunks, generic direct requests use
2.42% fewer kernel instruction attempts; exchange requests use
1.90% fewer with fast dispatch disabled. Fast direct requests are effectively
unchanged. These are QEMU instruction counts, not GCC or FPGA speedups.
Next keep session teardown encapsulation separate; broader copy-state reuse
and slot accounting require their own proof and bounded tests. No new task
ownership mechanism is needed, and flat-table support remains untouched.

## Native helper calls: direct and typed

The built-in adapter now calls required Linux helpers directly through one
shared internal header. Twelve obsolete module exports are removed. Build,
native task/I/O, directory/dup/time, private-tmp, spawn lifecycle and original
GCC with its official comparator pass together in 93.1 seconds (300-second
budget). Adapter text shrinks by 986 bytes; no runtime speedup is claimed.
ISA, QEMU and flat-table support are unchanged. Full SPEC remains separately
qualified on its older frozen kernel; do not transfer that verdict.
[Direct-helper evidence](../../runtime/virtual/tests/native-task/direct-helper-qualification.json).
Continue in small changes using the bounded quick gate; a further migration
should select one remaining adapter responsibility and its regression scope.

## Native changes: feedback within five minutes

Use the bounded quick-gate runner with a total budget no greater than 300 seconds,
covering build, selected regression tests and lock waits. A deadline is TIMEOUT,
never PASS. Select the native task/I/O, resource and spawn gates relevant to the
change and the original GCC test with its official comparator. Full SPEC is a
separate release/background qualification and must not block iterative work.

The native-only cleanup's focused gates pass on kernel `e2dca4c948f5`. Its long
remote SPEC rerun was intentionally cancelled to release the test host for fast
feedback; five entries completed execution, but no full official verdict exists.
Local x264 continues independently. Preserve all earlier complete qualification
records and the cancelled attempt. Do not delete flat-table support: the FPGA
profile still uses it; any further change needs an explicit RTL/runtime decision.

## 2026-11-07 — Full native C-port SPEC gate passed; RTL assessment next

All ten existing C-port entries now pass their original complete test inputs
and official comparisons on final kernel `1bd9b8ecf702`: 22 benchmark invocations,
four guest image validators and 25 official output comparisons. The final Perl
revision 07 completed in 4,831.9 host seconds with both comparisons passing.
[Final qualification](../../runtime/virtual/tests/native-task/spec-final-qualification.json).
This is functional QEMU qualification, not hardware performance or a port of
CPU2017's unported C++/Fortran/speed workloads.

The [organized RTL handoff](../plans/native-task-rtl-handoff.md) is ready for
implementation assessment. Select an explicit RTL/board base and assess checked
access, protected context transport, paged lifetime collection and interrupt-safe
raw tag transport against the executable gates. Keep the tested implementation
and QEMU pins separate from newer remote dev changes. FPGA implementation,
synthesis and hardware qualification remain the next separate milestone.

Keep historical failures and frozen packages intact. Perl revision 06 failed
only the original sort test; revision 07 preserves the core freed-scalar error
path and now passes the full benchmark. The application repair changes no ISA,
kernel or SDK. Use the pinned source-selection recipe and fresh objects when
reproducing this result; inputs and official comparators remain unchanged.

## 2026-11-06 — Native Linux task architecture

`native/linux-task-integration` starts from measured `a13e2ffaa9a2` in a separate
worktree. The selected endpoint is a Linux-owned Capstone task with protected
context/mm namespace state, architecture entry/return, capability-aware syscall
access, and Linux signal/restart/scheduling integration. CSRUNV remains the
initial privileged entry primitive; direct hardware traps are separately gated.
A new syscall that only wraps dom_ioctl and a vDSO are not substitutes.

A default-off in-tree task/architecture-return prototype now runs without a
scalar trampoline or context-owning control FD. It passes GCC exact output,
51 authority/ABI checks, one-slot blocking transport, compute STOP/CONT/KILL,
user-time accounting, admission-exception recovery and 41 copy-race scenarios.
The concrete Linux 6.1 transition contract and reproducible installer are present.
A matched four-run GCC comparison shows 0.2125% more total attempted instructions
(0.4019% more kernel work), so this first implementation is not a speedup.

Syscall microbenchmarks now isolate entry and argument ABI: 128 valid windows
show direct-register specialised read/write saving 61–74% versus exchange on
the task backend. A generic-dispatch control also improves, while task entry
alone remains more expensive. Cached musl getpid never enters Linux and is
kept distinct from a forced scalar request. These probe results are separate
from the implemented first slice: opt-in read/write/pread64/pwrite64 with nonzero
requests up to 64 KiB, preserving caches and checked-copy rules. Select once
before effects, return direct short results without refill, and require a
validated loader feature announcement. Larger calls and vectors keep their
existing paths. See the [reviewed migration plan](../plans/native-linux-task-integration.md#reviewed-first-musl-register-abi-slice).
[Syscall measurement](../../runtime/virtual/tests/native-task/README.md#syscall-path-and-direct-register-measurement).

The first opt-in musl migration now implements that reviewed slice, with a
validated launch-v3 feature announcement and strict scalar canonicalization.
Fast/generic and feature-absent tests pass, as do 41 pipe and 41 regular-file
race scenarios. Matched GCC objects produce exact output in four ABBA runs;
total attempts change +0.0411%, kernel +0.0833%: no observed speedup. Separate
route tracing finds only one 69-byte read eligible in this GCC input; its three
writev calls and other recorded services remain exchange. Attribute remaining
kernel work by service/phase before broadening the migration. Global v3 activation
requires rebuilt SDKs; full signal/cancellation and Linux policy gates remain open.
[Implementation, reproduction and evidence](../../runtime/virtual/tests/native-task/README.md#opt-in-musl-small-io-migration).

The short SPEC follow-up adds two runs per SDK variant for ImageMagick, lbm
and nab. All twelve runs pass original SPEC comparisons; input hashes match
original test data. Mean total attempts decrease 0.0375%, 0.0900% and 0.0035%
respectively (kernel decreases 0.2332%, 0.6355% and 1.3880%). This reinforces
that the small-I/O migration is functional but not a large total-work saving
for these inputs. [Results and raw evidence](../../runtime/virtual/tests/native-task/README.md#short-spec-test-input-comparison).

A syscall-heavy resident-file copy now tests the actual musl integration:
1 MiB in 64-byte blocks makes 32,768 read/write calls and saves 65.91% total
attempts, 64.96% kernel attempts. Larger 4-KiB/64-KiB buffers save 61.08%/46.47%
total attempts. All twelve measured windows pass byte-for-byte output checks.
These CPU-work savings are workload-dependent and are not hardware speedups.
[Reproducible workload](../../runtime/virtual/tests/native-task/README.md#syscall-heavy-workload-through-real-musl).

SQLite file-backed speedtest1 now completes in both SDK variants after adding
real native POSIX locks, bounded fcntl duplication, sync, truncate, unlink and
fd metadata services. All 32 host-reference SQL phases match in each of four
ABBA measurement runs and two separate route-diagnostic runs. Direct small I/O
reduces mean total attempts from 657.856M to 630.508M (4.1571%), kernel attempts
from 433.044M to 410.436M (5.2207%). The same two application objects and unchanged
SQLite defaults are used. This is a tmpfs CPU-work measurement, not disk latency
or crash-durability evidence. The earlier failed admission remains historical.

Real Linux/domain contention, blocking wakeup, killed waiters, duplicate-limit
failure without lost locks, close-release semantics, confined unlink and raw
flock capability checks pass in both modes. Host dispatcher checks pass 275/275
under ASan/UBSan plus ten existing negative controls. Existing I/O, authority,
entry and lifecycle regressions pass. Review also corrected shared-position
locking around native lseek. [Implementation, reproduction and records](../../runtime/virtual/tests/native-task/README.md#native-file-services-and-sqlite-comparison).

The measured direct arm migrates 1,460 reads and 823 writes. Its 5,862 POSIX lock
requests, 2,283 seeks and metadata requests still use the exchange argument ABI,
though Linux services them inside the native task backend. Next attribute those
costs and qualify further ABI migration; do not infer savings for those services
from the small-I/O result or label this complete Linux syscall coverage.

Next close the remaining policy and qualification gates: native syscall
audit/seccomp/tracing (currently rejected), full register/FP/bounds and raw-platform
negative matrices, exhaustive lifetime/failed-exec race tests, then capability
signal/restart semantics and direct register ABI. Current repeated start/kill
checks do not prove absence of all leaks. This is quantum-assisted, single-hart,
root-only work, not complete Linux compatibility.
[Implementation and verified evidence](../../runtime/virtual/tests/native-task/README.md).

[Architecture](../design/virtual-capstone/native-linux-tasks.md) ·
[Milestones and acceptance gates](../plans/native-linux-task-integration.md).

## 2026-11-06 — Preliminary native GCC measurement

`experiment/native-gcc-preliminary` extends frozen `ea6464a9b2a5` with native
file/status/vector/system syscall coverage and kernel-buffer Linux helpers.
The unchanged GCC SPEC test input now produces the exact reference in all four
order-balanced runs. Mean total QEMU attempts decrease 7.499% (58.461M to
54.077M), kernel plus module 10.855% (32.541M to 29.008M). Both modes pass 20
new coverage checks and 51 authority/ABI/protection checks.

Plain follow-up: all six orders of plain/launcher/native pass exact output
validation (18 runs). Mean total attempts are 32.893M / 58.402M / 54.029M.
Native saves 7.488% versus launcher and remains 1.643x plain. This compares the
existing RV64/musl and Capstone builds on the same patched measurement kernel;
compiler revisions are not matched for an isolated ISA-cost claim.
[Three-arm record](../../runtime/virtual/tests/copyable-only/results/gcc-three-arm.json).

Phase follow-up (fresh guest per invocation): native compilation/output itself
costs 24.205M attempts versus plain 13.186M. About 55% of the native-minus-plain
excess occurs in startup/initialization and finalization/exit, 45% during
compilation/output. Kernel+module accounts for about 74% of the latter excess.
Next inspect allocation/mapping/fault work inside compilation; the native task
entry alone cannot be assumed to remove it. All six outputs and phase-count
conservation pass, including a wrong-boundary negative control.
[Phase evidence](../../runtime/virtual/tests/copyable-only/results/gcc-phases.json).

Memory follow-up: eight reference-exact fresh-guest runs isolate two existing
fault switches. Direct anonymous fault resolution plus disabled fault-ahead
saves 2.02% total, 3.97% in compilation. Mapping creation remains 281 native
versus 118 plain, all 281 native creations matching heap-mapping entries;
malloc implementation entries differ only 3.16%. Next isolate allocator
layout/alignment/group mapping amplification, preserving bounds and lifetimes.
No runtime defaults changed. [Memory diagnosis](../../runtime/virtual/tests/native-integration/README.md#gcc-memory-work-diagnosis).

Allocator attribution clarifies the cause: wider GCC pointers/records double
195 line-note allocations (3200->6400 bytes) and 65 pointer arrays (2048->4096).
Those two cohorts localize 124/163 extra mapping creations. Their raw allocator
requests have no extra alignment padding. Total malloc request volume is 1.87x,
not nearly equal despite the similar call count. Built mallocng matches pristine
1.2.5 plus patches 0009/0010; group release-policy functions are unchanged.
Four exact-output argument traces and repeated-sequence checks pass. Next isolate
reuse for these cohorts while preserving object bounds/lifetimes; do not assign
this mapping delta to brk or native task entry.
[Allocator diagnosis](../../runtime/virtual/tests/native-integration/README.md#why-the-gcc-heap-creates-more-mappings).

Ordinary-musl replay now isolates request-size effects: plain and Capstone
allocation/free histories produce 118 and 296 mappings in normal RV64 Linux
processes. Doubling only the two plain cohorts raises 118 to 245; halving them
in the Capstone history only lowers 296 to 277. Thus request growth is causal,
but allocator history/other sizes interact: the earlier 124/163 localization is
not an independently removable fraction. Eight fresh-guest replay runs pass;
plain reproduces GCC's original 118 mappings / 94 unmaps. This uses the same
patched kernel and is not a full computation/access-pattern replay. No production
defaults changed. [Replay evidence](../../runtime/virtual/tests/native-integration/README.md#ordinary-linux-allocator-replay).

This is a bounded experiment, not completion of native Linux compatibility.
Five SIGACTION and one IOCTL_BUF request are still refused in this unsignalled
run; GCC tolerates them. The exchange ABI and ioctl entry remain. Next qualify
native caught-signal/ioctl behavior and larger workloads before extrapolating
this startup-inclusive small-input result or undertaking the full task rewrite.
See [scope and reproduction](../../runtime/virtual/tests/native-integration/README.md#preliminary-native-gcc-result).

## 2026-11-06 — Qualified kernel syscall prototype

On `prototype/copyable-only`, the narrow Point 2 kernel consumer is implemented
and measured. Both dispatchers pass 51 ABI/authority/protection checks plus 10
entry checks, including two blocked processes sharing one hardware slot; both
pass all 41 deterministic RT cases (17 negative controls). Launcher regressions
still pass 22 checks each pinned/unpinned, and raw platform admission passes.
The default-off native path requires matching checked-copy/transport features,
a private FD broker and the normal-Linux mprotect wrapper. No legacy ownership
instructions return. Gemini Argon assisted review.

Median total QEMU attempts versus launcher: read 1 byte -54%, read 64 KiB -74%,
write 1 byte -40%, write 64 KiB -68%. Cached launcher getpid is faster; small
writes increase kernel/module work despite reducing total work. See the
[qualified integration and reproduction](../../runtime/virtual/tests/native-integration/README.md)
and [source import boundary](../design/virtual-capstone/syscall-import.md).

GCC follow-up: the existing launcher passes the unchanged SPEC test input twice,
but both native dispatch modes exit before producing output. Diagnostics expose
missing openat/newfstatat/writev plus signal, sysinfo and prlimit64 requests.
These syscall families need safe support and a reference-validated GCC rerun;
there is currently no GCC speedup measurement for Point 2. See the
[GCC attempt record](../../runtime/virtual/tests/copyable-only/results/gcc-native-check.json).

Next milestone is Point 3: native Linux task/architecture-return integration,
with explicit signal/restart/process semantics. The current ioctl trampoline
is only a prototype entry mechanism. Before broad workloads, extend unsupported
syscalls and requalify their authority/FD policies; measure remaining bounce
copies separately. MC's pinned mapping pool remains deferred. No full native
SPEC, SMP, DMA or RTL qualification is claimed.

