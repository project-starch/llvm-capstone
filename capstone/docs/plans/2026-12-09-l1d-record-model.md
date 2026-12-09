# Do lifetime-record reads make Full more L1D-capacity-sensitive? A twin model, pre-registered

*rtl lane, 2026-12-09. Asked by the runtime lane, low priority. This note is pushed before the run.*

## Why

The runtime lane's board HPM on the nb seals (kit nbhpm, PREREG runtime/b5b2-linux fc3bef5351c0) splits mcf's extra L1D
misses into two steps:
- Plain to Spatial (S−P): the footprint.
- Spatial to Full (F−S): 0.241 G extra misses against 0.184 G lifetime-record reads.

**E2 already covers S−P.** E2 (lane land/rtl-evariants, 2026-11-08-bitstream-variants-e1-e4.md, "E2 result") found 16
ways ratio-neutral on mcf: Plain −0.176 G, Capstone −0.190 G.

**E2 is blind to F−S.** Its Capstone side came from qemu-rvcm.patch, which feeds the L1D model only the effective address
of each in-context capability access (`dcm_access(addr, is_store)` at the end of `capstone_check_access`). Record reads
never reached the model, so E2 says nothing about whether a larger L1D catches them.

On nb-full the record read goes through the L1D. A verdict-cache miss in the LSU starts a probe. The revocation unit
reads the record on D-cache port 2 (`cva6.sv:2577`, `dcache_req_ports_rev_rd`), and loads allocate. In a virtual context
the address is `srevroot + slot * 16` (`ex_stage.sv:2459`) for a flat table: one record per 16-byte line. The verdict
cache is 64 sets × 4 ways (`load_store_unit.sv:302-303`), the geometry E2's RVCM model already simulates as `64x4`.

## Instrument

qemu-rvcm (capstone-qemu 533163eb25 + the E2 hooks + the 2026-11-16 RCM record-cache model) gains three more L1D model
instances. Each uses E2's L1D model unchanged (16-byte lines, 256 sets, random replacement, loads allocate, stores do not):
- **F8, F16:** 8 and 16 ways, fed every in-context data access (as E2) PLUS, before the access, one load of
  `(srevroot + (id & 0x3ffff) * 16)` whenever the 64x4 verdict model misses. That is the probe's record read; the replay
  then re-executes the access. The record address is tagged in a separate address space (bit 63), because srevroot is
  physical and E2's data tags are virtual. Bits [11:4] index as in the RTL.
- **FC8:** the record-feed control. It is F8 with every record read sent to one fixed line, so its record reads hit after
  the first fill of each window. FC8 − S8 must come out near zero. If F8 − S8 is large and FC8 − S8 is not near zero,
  the feed is wrong.

S8/S16 are E2's existing data-only instances. Spatial in the model is "Full's own access stream without the record
reads": it isolates the record traffic exactly. It does not reproduce the Spatial binary's own stream; S−P is E2's
business.

Excluded, with a bound: record reads by lifetime operations (allocation, derive, revoke walks). mcf test runs 64,004
nodes, 0 collections. That is about 10^5 such reads against about 1.8 × 10^8 probes. Record writes are excluded because
stores do not allocate.

Run: E2's kit and stage, unchanged — kit-rvcm-etq, stages-eval-b1/505.mcf_r-test-capstone-lifetimes-devmk, icount
shift=0. gcc (502.gcc_r-test devmk, same kit) follows if mcf finishes in about an hour. For gcc only the shape rule (3)
below applies; no numbers are predicted.

## Controls (before any reading is believed)

- **C0:** S8, S16, S32 and S8-LRU equal E2's Nov 8 readings exactly: 3,384,437,819 / 3,194,829,262 / 2,923,839,956 /
  3,302,272,035. The kit, stage and icount are the same, and the new instances do not touch the old instances' random
  state. If they differ, report it, and still grade on same-run differences, which do not depend on run-to-run identity.
- **C1:** the 64x4 vctx verdict-miss count equals Nov 8's 180,583,755. This also reproduces the runtime lane's silicon
  record-read count, 0.184 G, to about 2 %.
- **C2:** in each F instance, loads = S loads + the 64x4 vctx miss count, exactly.
- **C3:** FC8 − S8 < 0.01 G.

## Predictions (written before the run)

Basis: records are about 5 % of L1D fills (0.18 G of about 3.56 G). With random replacement a record line therefore
survives only about 100 record reads at 8 ways and about 200 at 16 ways. Record reuse that the 64x4 verdict cache misses
sits mostly at distances around 1k-4k ids: the RVCM readings give 128x8 −4 % but 1024x4 −67 %. So both L1D sizes miss
almost all record reads. Pollution (data lines evicted by record fills) is estimated from E2's slope of 0.19 G per
2,048 lines.

1. F8 − S8 in [0.17, 0.22] G. That is the record reads, almost all missing, plus 0 to 0.04 G of pollution.
2. F16 − S16 in [0.16, 0.21] G.
3. **The rule:** (F16 − S16) / (F8 − S8) ≥ 0.85 means "F−S barely moves", the expected reading. Below 0.70, the record
   traffic IS capacity-sensitive, which reopens an L1D build for the temporal step. Between 0.70 and 0.85 is reported
   as partial, with no build.
4. Record-read L1D hit rate under 10 % at 8 ways and under 15 % at 16 ways.

## Readings (2026-12-09, mcf test, one run, 15:00-16:09 local)

qemu-rvcm binary sha256 71d65b20… (the pre-registered build, recomputed after the run); the patch is kept beside the
output (`perf/rvcm/rec1/qemu-rvcm-dcmf.patch`). The run passed: rc 0, specdiff 2/2, nodes 64,004, collections 0.

**gcc was not run.** The lead's standing rule is "never gcc test, only gcc train", and the plan above named gcc test. The
gcc step was dropped before it started. gcc train was not attempted: the runtime lane ruled that mcf alone settles the
decision.

| item | pre-registered | read | |
|---|---|---|---|
| C0 S8 / S16 / S32 / S8-LRU | = Nov 8 | 3,384,445,922 / 3,194,817,244 / 2,923,849,228 / 3,302,272,935 (Nov 8: …437,819 / …829,262 / …839,956 / …272,035) | MISS by the letter |
| C1 64x4 vctx misses | 180,583,755 | 180,583,760 | MISS by the letter |
| C2 F loads = S loads + R | exact | 9,078,777,610 = 8,898,193,850 + 180,583,760, all three instances | PASS |
| C3 FC8 − S8 | < 0.01 G | 0.0005 G (FC8 record misses 440,028 of 180.6 M) | PASS |
| P1 F8 − S8 | [0.17, 0.22] G | 0.1823 G | PASS |
| P2 F16 − S16 | [0.16, 0.21] G | 0.1863 G | PASS |
| P3 ratio | ≥ 0.85 = barely moves | 1.022 | **BARELY MOVES** |
| P4 record hit rate | < 10 % / < 15 % | 0.98 % (8 ways) / 3.66 % (16 ways) | PASS |

**C0 and C1 miss by the letter.** The vctx load count equals Nov 8's exactly (8,898,193,850). The miss counts differ by
10^-6 relative. That includes S8-LRU (+900), which is deterministic given its input and uses no random state, so the
address stream itself differs slightly between the two runs. The new instances did not cause it. As pre-registered, the
grade stands on same-run differences.

**Reading.** At 8 ways 99.0 % of the record reads miss the L1D, and at 16 ways 96.3 % do. Pollution is small: 0.0035 G
at 8 ways and 0.0124 G at 16 ways. Doubling the L1D removes 4.8 M record misses and adds 8.9 M pollution misses, so the
record traffic's extra misses go UP slightly with capacity. The F−S step is not capacity-sensitive at 16 ways. Together
with E2's ratio-neutral data side, this gives no case for an L1D build. Reuse sits beyond the L1D: the RCM line of the
same run gives 1024x2 record-cache misses of 1.84 M against 180.6 M.

**That 1.84 M is NOT a record-cache candidate.** 1024x2 of 64-byte lines is 128 KiB of records, a reuse bound. Its
misses equal the run's per-window distinct lines exactly (`RCM windows 32512 lines 1843053`), so all are compulsory. The
run's 32,512 flush windows are the E2-era twin's (icount shift 0, about 27 s guest time), far fewer than silicon's
about 664 k ticks. At the paper's 8 KiB (64x2) the same run misses 47.9 M (73.5 % hit). That agrees with rcm-lb's
write-coherent RC on the ic7 Line B trace (44.8 M of 184.0 M) and with B5's silicon calibration (74.5 %). The RC's
status is the record-cache-model README's: UNDECIDED, pending a bound on its miss cost.
