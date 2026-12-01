---
name: board-run
description: >-
  Run a program on the Capstone CVA6 FPGA board: bake it into the buildroot image, boot,
  invoke it, classify the result, release the board. Use for ANY board execution — silicon
  ladder rungs, SQLite staged probes, a new minimal repro — and before interpreting a run
  that produced no result. Covers the ordering rule that makes verdicts valid, the
  entry-stall vs real-wedge distinction, and the checks that must pass BEFORE spending a
  boot. Never ship a program over UART.
---

# Running a program on the Capstone FPGA

Board time is the scarce resource and most wrong verdicts in this project came from the
harness, not the hardware. This skill is the decision procedure. Full background:
`capstone/docs/ref/HOW-TO-LAUNCH-ON-FPGA.md`.

## 0a. FIRST: search the handoff docs for the symptom AND the failing function name

Before designing any experiment, grep `capstone/docs/` for the symptom and for the name
of the function/construct involved. On 2026-08-06 hours went into re-deriving a localization that
already had a **dedicated design doc** (`design/cap-local-aggregate-init-plan.md`), a **four-variant
board experiment** that had already isolated the shape (`ref/ISSUES.md` ~:1543), and **two landed
compiler fixes**. A single grep would have redirected the whole day.

```bash
grep -rn "<failing function>" capstone/docs/ | head
grep -rln "<symptom phrase>"  capstone/docs/
```

Prior art also tells you which prior results are trustworthy: several were measured with
instruments later shown to be broken, and the docs say so.

## 0b. RUN THE PREFLIGHT GATE

    bash capstone/tests/preflight-board-run.sh      # exit 1 = BLOCKED

Deterministic, never delegated, same standing as `precommit-scan.sh`. It checks the construct is
in the artifact, images are distinct, the control has a published passing record
(`ref/known-good-controls.md`), the DTS matches the resident bitstream, and the slot budget.

**A boot run with the driver's preflight off (`PREFLIGHT=0`, as every vp2 Tier 1/2/3 recipe does) is UNGATED,
and its record must say so.** The driver itself prints "Any verdict from this boot is UNGATED -- say so when reporting
it". A whole Tier 3 campaign's records omitted this until an auditor read the driver logs (2026-10-18). State it in the
result lines and the commit message. Name the checks that stood in for the C-gates: image identity by sha256, the
fault line's image hash, the firmware cap, and the recipe's pins.

## 0. Before you spend a boot — three offline checks

Each of these has cost real board time when skipped.

1. **Verify the artifact does what the source says.** Disassemble and confirm the construct
   under test is actually present. A "repeat the load N times" ladder was CSE'd into ONE
   `ldc` regardless of N — memory barriers did not stop it — so the whole set tested nothing.
   ```bash
   llvm/cmake-build-debug/bin/llvm-objdump -d --triple=capstone64-unknown-elf <x>.dom
   ```
2. **Make every run RETURN a number.** A probe that hangs yields one bit ("somewhere after
   the last marker"). A probe that returns a wrong value tells you which slot, how many, and
   is bisectable. Prefer a clamp/early-return/sentinel over observing a hang.
3. **Give each arm a distinct sentinel.** Never reuse a value that a legitimate control also
   returns, or "not compiled in" reads as "control passed".
4. **Is the construct REACHED, not just present?** The costliest error of the 2026-08 session:
   five probes were built against a glue that never calls the code they tested. The symbol was in
   the binary and disassembled fine — it was dead. `DOMAIN_GLUE` defaults to **`generated`**
   (`build-ladder-domain.sh:22`), and `start-gp-captable-generic.S` has **zero** references to
   `cap_init`, while `start-gp-captable-interp.S` has 15. So:

   * a probe with **capability-bearing initialised globals** (`static char *p = data;`) MUST be
     built `DOMAIN_GLUE=interp`, or those globals silently never get a tag — correct under QEMU,
     wrong on silicon, with no build-time signal;
   * confirm reachability, e.g. `grep -c cap_init` on the glue you actually built with, or a
     probe whose value can only be produced by the code under test.

   Note the QEMU differential CANNOT catch this class: code that never runs passes emulation too.

5. **Sizing knobs — use the ones that exist.** `DOMAIN_WINDOW=<bytes>` sets the globals window
   (`build-ladder-domain.sh:42-45`) and `DOMAIN_BASE_VA=` relocates the entry (`:66-67`); they
   are different things. `DOMAIN_WINDOW=0x150000` reproduces SQLite's geometry on an 11 KB rung.
   **Do not hand-write a linker script:** `link-gpfree-32k.ld` does NOT place
   `.capstone_gp_initdesc`, so lld orphan-places it, `globals_off` reads as ~0x3f0 and the
   monitor aborts with `capstone_error 0xB10B`. Use the DEFAULT `link-gpfree.ld` plus
   `DOMAIN_WINDOW`.
6. **Under the silicon (gp-captable) ABI, list every `delin` outside `_start` and justify each
   one.** The RTL's DELIN raises UNEXPECTED_CAPABILITY_TYPE on any non-LINEAR operand, a wedge, while
   QEMU's helper returns early, so the emulator never shows it. String literals, cap-table globals
   and monitor-shared regions all arrive NON-linear in the silicon build. This cost boots three
   times: S-02, S-15, and the repro322 corpus's print helper (2026-10-01, every case wedged at its
   first print). The known-good case is `sublet_take` de-linearising a linear grant. Anything else
   needs a reason, or the `#ifdef CAPSTONE_GP_CAPTABLE_ABI` guard `sqlite_capstone_domain.c` uses:
   ```bash
   llvm-objdump -d --no-show-raw-insn <x>.dom | awk '/^[0-9a-f]+ </{fn=$2} /\tdelin\t/{print fn}' | sort | uniq -c
   ```
   Not a preflight gate on purpose: whether a `delin` is safe depends on its operand's type, which a
   static scan cannot see, and images that run correctly on silicon have one in `sublet_take`.
7. **A reused image is only as fixed as its build.** "The same image as last time" keeps a run
   comparable, but it also keeps every bug that image was built with. When the resident bitstream
   needs a runtime fix, check that the fix is in the image itself before reusing a frozen one. The
   check is the fix's own instruction in the image's text, not the build date. Under the full bounds
   scheme (fpb_*, sublet_*), a Sublet-runtime image must carry a07a11194fa0's SHRINK
   (`(w & 0xfe00707f) == 0x0200105b`, four in a fixed build). Without it, carves alias. On 2026-10-16
   H1, R1, M1 and M2 reran September images that had 0, and H1's REVOKE finding had to be
   retracted (dev 783fb0f93f7e).
8. **An unattended script is armed only after a stubbed dry run.** Before a session or chain is armed to run on the
   board without you (after a flash, or behind another run), run a copy with ONLY the board calls stubbed (runner,
   upload, flash) on recorded data. Waits, locks and gates run for real, from the parent the armed run will have. It
   must reach its last rung and exercise each branch of its gates, and each injected failure must be asserted to have
   changed its input. Keep that output beside the pre-registration. `bash -n` is not this. On 2026-10-17 vp1 flashed,
   then its session died on its first line (`local W=... F=$W/...` under `set -u`), and nothing had shown it until the
   board was waiting. The same night, a chain's dry run passed with its board-free wait stubbed. That wait matched the
   chain's own parent and had no bound, so it would never have returned.
   **One branch is a boot that goes SILENT mid-stage after a clean control:** replay a capture cut inside a stage, and
   check the session logs it NO READING and does not end DONE. On 2026-11-30 a session logged "four boots read" and DONE
   when its grader had read three of the four as NO READING: its read check covered the control and the readback, never
   the run's end or the grade's done=yes.

9. **Check the run against the board it goes to, not against its rehearsal.** A stubbed dry run replaces every board
   call and a QEMU gate runs another kernel, so neither sees what differs on the real board. Before arming, run
   `python3 capstone/tests/board-env-check.py <board> <kit> <stage dirs>` (exit 1 = STOP). It checks three things:
   - the board's own console URL file, and that the kit's board-run.sh will read it;
   - that the kit module is the 18-bit build on bitstream 3 and C.5a;
   - that every /proc, /sys and capstone_vm parameter the stages read exists on the board kernel (its .config) and in
     the kit module.
   On 2026-11-05 four defects of this class passed the dry runs and the QEMU gates: board 2's console URL in a driver
   and in a board-1-derived kit, a 16-bit module that gcc train01 overflowed, and a probe that read
   /proc/self/pagemap, which the board kernel lacks. Two cost boots. A new kind of check belongs in the script, not in
   this list.

## 1. Bake it in — never UART

UART delivery is 16 chars per HTTPS round trip: minutes per ~10 KB domain. Baked, ten
domains run in ONE boot in ~5 minutes, because a 10 KB file is free inside a JTAG upload
that happens anyway.

```bash
O=capstone/caplifive-system/sw/buildroot/overlay/test-domains
T=capstone/caplifive-system/sw/buildroot/build/target/test-domains
cp -f <artifact> "$O/" && cp -f <artifact> "$T/"      # BOTH — buildroot packs $T
cd capstone/caplifive-system/sw/buildroot
make TARGET=fpga build LINUX_PAYLOAD=1 A=linux-rebuild  CAPSTONE_CC_PATH="$(realpath ../../../capstone-c)"
make TARGET=fpga build LINUX_PAYLOAD=1 A=opensbi-rebuild CAPSTONE_CC_PATH="$(realpath ../../../capstone-c)"
# Since 2026-09-07 the tree is one source for both targets (docs/plans/monitor-unification.md):
# TARGET=fpga is the default, the output directory is build-fpga/ with `build` a symlink to it in
# this checkout, CAPSTONE_CC_PATH is required and every build prints the compiler it used.
```

`A=linux-rebuild` **first**: buildroot does not track `overlay/` → cpio, so an OpenSBI-only
relink silently ships the OLD initramfs.

**A change to the kernel MODULE or the userspace library needs `A=modcapstone-rebuild` BEFORE
those two.** The pair above rebuilds the kernel and relinks the firmware and does *not* re-rsync
the `package/modcapstone/` sources: buildroot has already stamped `.stamp_rsynced`, so the bake
succeeds, the cpio is rebuilt, and it carries the PREVIOUS `.ko`. Caught 2026-09-11 by checking
the built artifact — the module string added that day was absent from a `.ko` whose bake reported
rc=0 on both targets, and only the size differed (31,144 vs 31,504 bytes). Order is
`modcapstone-rebuild` → `linux-rebuild` → `opensbi-rebuild`, and the Makefile explains why
(`Makefile:102-118`): module and domain targets FEED the rootfs, OpenSBI CONSUMES the Image.
**Verify from the artifact, not the bake's exit status** — grep the built `.ko` and the cpio for a
string that exists only in the new code, with a string present in both as the positive control.

**A DIFFERENT module (not a rebuild of the stock one) is ONE per boot, and it fixes what the boot
can run.** Four facts, each of which cost a B0.7 boot on 2026-10-04:
- The board kernel cannot unload modules (`rmmod`: "Function not implemented").
- Every driver runs `[ -e /dev/capstone ] || insmod /capstone.ko` before the first rung. So the
  module under test must BE `/capstone.ko` in the image. Loading it from a rung is too late.
- The process-ABI module serves ONE API per load. The first legacy ioctl, even an unrecognised one,
  makes `PROCESS_ENABLE` EBUSY. So a classic `lpc` control cannot precede a `capstone-exec` rung.
  Its DOM_CREATE struct also differs in size (`copy_len`), so lpc's create fails on that module.
- A module built by hand (`make -C linux M=...`) skips `external.mk`'s FPGA `-march=rv64g`. Its
  compressed call sites then make the kernel's relocation code take a misaligned load, which the
  monitor cannot handle, and the board hangs inside `insmod` with MCAU 4. Before baking, count the
  module's 2-byte instructions in `objdump -d`; the count must be 0.

**Retire before you stage, every time — the image is DERIVED from the run, not accumulated:**

```bash
bash capstone/tests/stage-board-domains.sh --apply $BAKED_RUNGS   # dry-run without --apply
```

It makes overlay **and** the buildroot target dir hold exactly {controller} ∪ {package files} ∪
{this run's rungs}, moving everything else to `/tmp/capstone/overlay-attic` — by explicit name,
never a glob (a prefix glob once deleted the package-installed `sbi.dom`), and nothing is deleted
because a `.dom` is cheap to keep and expensive to rebuild once its flags are forgotten.

**This applies to EVERY staging path, including a purpose-built bake script.** The rule is easy
to skip precisely because skipping it is invisible: each bake works, and the image just grows.
On 2026-08-13 a SQLite bake script staged its variants directly and never retired the previous
set, so fourteen ~1.5 MB domains accumulated across one afternoon — **23 MB of domains of which
four were live**, and the initramfs went 21.7 MB → 27.9 MB. Nothing failed; every boot after that
just paid for it on the JTAG upload, and the growth is fastest exactly when boots are most
frequent. A bake helper that does its own staging must retire its own previous set — from a
**manifest of what it staged**, so it can only ever remove what it can prove it created — or call
the script above. `bake-sqlite-doms.sh` now does the former and prints the image size delta.

Check the size when a boot feels slow, and treat growth as a bug rather than as weather:

```bash
ls -la capstone/caplifive-system/sw/buildroot/build/images/rootfs.cpio
du -sh capstone/caplifive-system/sw/buildroot/overlay/test-domains
```

(Image size is **not** a known cause of the R-16 entry stall — that was measured and ruled out:
zero bytes transferred, 12 loads inside a 300 s budget, pruning every domain saved 0.47 %. Shrink
the image to keep boots cheap, not as a remedy for a stall.)

Why a script rather than "prune when it looks big": the overlay reached 111 files / 35 MB in one
session, costing 30.6 min of JTAG across 39 boots plus a boot lost to HTTP 413. The gates added
afterwards did not close it — measured against the next session's 26 files / 1.91 MB, C9 would
have blocked on **nothing** (25 were under its per-file threshold, and the 1.5 MB one was on its
exemption list). Accumulate-then-prune fails because the prune depends on someone noticing.

Firmware identity is the **hash, never the size**: buildroot pads in 2 MiB steps, so two
different images routinely have identical sizes.

## 2. Run it

```bash
export FPGA_URL="$(cat ~/.claude-kisp/secrets/fpga-console-url)"   # credential — never commit/echo
export FPGA_FW=.../opensbi-custom/build/platform/fpga/ariane/firmware/fw_payload.bin
```

| Running | Driver | Key env |
|---|---|---|
| ladder rungs | `fpga_driver/run_baked_rungs_fpga.py` | `BAKED_RUNGS`, `BAKED_TIMEOUT`, `LADDER_FPGA_DIR`, `BAKED_OUT` |
| SQLite / staged probes | `fpga_driver/run_sqlite_stages_fpga.py` | `SQLITE_STAGE_DOMS` (`dom:selector`), `SQLITE_STAGE_TIMEOUT`, `PROBE_SCOPED_OUT` |

**`SQLITE_HOST` applies to EVERY arm, and the two hosts take different argument orders.**
`lpc` (ladder) is `lpc <name> <dom>`, so ladder entries are written `name:/path/x.dom`.
`sqlite_host.user` is `sqlite_host.user <dom> [--slt <test>]`, so its entries are `/path/x.dom`
or `/path/x.dom:--slt /path/case.test` — **no label**. Put a `label:` on a SQLite entry and the
label becomes argv[1], i.e. the domain path. **Since 2026-09-11 the host catches this earlier
and the signature changed**: the real `.dom` path lands in argv[2], which is now required to be
a probe-stage NUMBER, so the host exits 2 with `unrecognised option /path/x.dom` before it ever
calls `capstone_init`. Older captures show the previous signature instead -- `Failed to open the
file.` from the loader, with the domain never loading. Because one host serves the whole run, **a ladder rung and a SQLite
domain cannot share a boot** — pick a control that uses the same host (for SQLite, the same
domain with no `--slt` runs its built-in workload and returns).

The driver already hard-stops on this and calls the arm a PHANTOM, refusing to read the
`SQ: G/enter` / `SQ: H/return` markers that follow — they belong to a domain that was never
loaded. Trust that guard; it is there because those markers otherwise look like a real run.

**A `host|label:args` arm runs that program instead of the host, and it must print a marker the driver
accepts as its result**, or the driver HARD STOPS at it ("… produced None, not a staged marker") and the
rest of the boot is lost. The accepted forms are `RESULT <x> retval=<n>`, `BASELINE-PROBE <what> = <digits>`,
or a probe host's own verdict. Before baking a new kind of arm, run its program and match the output against
those regexes in `run_sqlite_stages_fpga.py`. A `/proc/meminfo` arm that printed only the file cost boot
p1s16-c5 this way (2026-10-16).

```bash
cd capstone/tests/rtl-smoke
BAKED_RUNGS="ctl_rung unknown_rung" python3 -m fpga_driver.run_baked_rungs_fpga
```

`FPGA_FW` has no default on purpose — an implicit one silently boots whatever was built last.

**START `board-watchdog.sh` YOURSELF. Nothing starts it for you, and `ENTRY_STALL_S` does
NOTHING without it.** This sentence used to read "(the SQLite staged path does)" and that was
false: `run_sqlite_stages_fpga.py` never references `ENTRY_STALL_S` at all — only the watchdog
reads it. Exporting it into a driver and believing you were covered is what cost **boot sw64
eight hours** on a domain that faulted in its first seconds. Launch it beside the runner:

```bash
python3 -m fpga_driver.run_sqlite_stages_fpga > $OUT/driver.log 2>&1 &   RUNNER=$!
ABORT_ON_ENTRY_STALL=1 ENTRY_STALL_S=420 \
  bash board-watchdog.sh "$OUT/driver.log" 900 "$RUNNER" > $OUT/watchdog.log 2>&1 &
```

Point it at the **live `driver.log`** — `PROBE_SCOPED_OUT`/`PROBE_RAW_OUT` are only written when
the run ends, which is too late to abort anything.

**It is safe beside a legitimately silent multi-hour arm**, so there is no trade-off to agonise
over: it kills only when the last share marker is `SHA5` with no `SHA6`. Plain idle-limit
exceeded merely prints `STALE`. That distinction is the whole point — a workload arm can be
silent for hours *after* `SHA6`, and an entry stall is silent *at* `SHA5`.
**Except where no `SHA6` ever comes: a vexec batch (the kits' `board-run.sh`) runs in a process, never
prints `SHA6`, and so ANY silence of `ENTRY_STALL_S` after boot aborts it.** There the entry-stall limit is
a whole-run silence limit: size it above the longest legitimately quiet case, e.g. above the in-guest
per-case guard. On 2026-11-24 the kits' hardcoded 420 s cut two PHP asan-blind boots in a case the twin
already read as spinning to the 800 s guard (nested amendment 7, bkit112 makes it `BOARD_ENTRY_STALL_S`).

**Afterwards, confirm it actually ran** (`grep -c '^ALIVE\|^QUIET' watchdog.log`), because
"configured but never started" is precisely the failure it exists to prevent, and it is invisible
otherwise.

**Keep `ENTRY_STALL_S` ≥ 260.** The JTAG upload is **133–227 s of entirely legitimate UART
silence** (~130 KiB/s), so a lower threshold aborts healthy runs *mid-upload*. The old 45 s
default did exactly that and produced a session's worth of false "will not boot" / "cyclic boot" /
"firmware is broken" diagnoses. Scope any log scan to **this run's own `load_image`** — the
console replays ~548 KB of the previous boot on connect, so grepping the whole log matches
stale markers. **Read results from the driver's per-rung transcript (`BAKED_OUT`, already cut per
rung), never from the raw `driver.log`,** and scope even a live watch to the lines after this run's
`monitor load_image`. On 2026-10-18 a monitor over the raw `driver.log` reported the previous boot's
grant refusals and fault lines as the boot in progress. Only their repeated base addresses gave them
away.

**During rungs the console shows only KERN_EMERG.** `cold_boot` sets `/proc/sys/kernel/printk` to 1 before the first
rung (`run_ladder_perf_fpga.py:201`), so a module's pr_warn or pr_err never reaches the transcript. The rfence
warnings you see are boot-time, from before that setup. Read kernel lines in the guest script with `dmesg` after the
step, matched by content. Positive-control the read with a line that must have fired in the same window. Boot r11
(2026-10-18) lost its whole diagnostic this way, and an earlier "A/D refuted" rested on the same invisible lines.

### Switch values are not just a mux selector — the low three bits steal the console

Setting the virtual switches to read a debug register also drives three control bits, so a
**switch value is UART-safe only when `(value & 0b11) == 0`**:

| bit | effect |
|---|---|
| `sw[0]` | takes the **console TX pin** away from the 16550 on EVERY bitstream: the FPGA top has `uart_debug_takeover = sw[0] \| uart_debug_active` and `tx_o = takeover ? uart_debug_tx_i : uart_tx_apb`. On tracer bitstreams (vp2 and earlier) the pin then carries the tracer; from bitstream 2 on (no tracer) it carries the core's debug printer. Either way shell output is not lost — it is never transmitted. (A 2026-10-24 note that sw[0] "does nothing" without the tracer was wrong and is retracted.) |
| `sw[1]` | tracer bitstreams only: **arms a one-shot trace dump** over that same pin. Edge-triggered, streams the whole buffer, and **outlives the switch value that armed it**. From bitstream 2 on it does nothing beyond the aperture select. |
| `sw[2]` | tracer bitstreams only: ring-buffer mode. Harmless. |

Cost of learning this the hard way: **one boot read as a kernel hang** (switches left at 255 —
odd — so the next domain's shell line was never echoed; the core was fine), and two more killed
pre-emptively. A domain that goes quiet because its TX pin was taken is **indistinguishable from
one that wedged**.

Rules that follow:

* **Never HOLD an odd value while a domain runs**, and park back at 0 after any read, **confirmed by a
  fresh `switch_state` reading all zero**. A park whose confirmation times out did not happen: on
  2026-11-14 an aperture read's `finally: setsw(0)` timed out and left board 2 at 217, and the next four
  boots sent no UART byte. `FpgaConsole.power(True)` now parks verified before every power-on
  (`switch_park.py`); a hand-rolled session must read the state back itself. Most useful
  apertures are odd — `191` (the trap-log clear), `197/199/201/203`, `225`, `249`, `255` — while
  `196`, `200`, `204`, `224` are safe.
* **The trap summary (`255`) has no safe aperture.** It exists only at bank `3'b111` reg
  `5'b11111`; `254` is a different field. Do not sample it mid-run.
* **Beware the armed dump** (tracer bitstreams, vp2 and earlier). `191` sets `sw[1]`, so every trap-log clear arms a dump. Holding any
  odd value later reconnects the tracer **mid-stream** and injects binary into the console.
* **Post-run odd reads are safe by construction**: `debug_led_o` goes to the LEDs, a different pin
  from the console TX, so an odd aperture cannot corrupt the reading itself — it can only steal
  console output happening at the same time.
* **A read of a RUNNING core is an OR, not a snapshot.** The LED pulse stretcher holds every bit high
  for about 2^20 cycles (`ariane_xilinx.sv:956-966`), so each dynamic aperture (192-195, 219-227) reads
  as the OR over that window. Idle Linux is running. Only a still core gives a snapshot: wedged, or
  parked in `wfi` with interrupts masked. At rest, only 228 (the switcher's last index), the latched
  trap log and the R-43 record read true. The first resting read on vp2 gave a commit count of 7 for a
  4-deep queue (2026-10-18).

## 3. THE ORDERING RULE — this is what makes a verdict valid

**The drivers do not reboot between programs, and a wedged program takes the core.**
Everything after the first failure is collateral, not a result.

* **At most ONE unknown per boot**, placed **last**, after a known-good control.
* **Read a run no further than its first failure.**
* Everything expected to return goes first, ascending.

This produced a wrong verdict within an hour of the baked path existing: an arm failed at
position 4 of a 6-program boot, and positions 5 and 6 were recorded as failures. Re-tested
one-per-boot, position 5 **passed**.

**Always run a known-good control FIRST in every boot.** It separates "this image failed"
from "board/firmware/boot failed" — and the control has its own failure rate, so a boot
whose control fails is **VOID**, carrying no verdict about anything.

If using `run_ladder_perf_fpga.py` with `LADDER_ONE_BOOT=1`, rungs must be linked at
**distinct entry VAs** (`DOMAIN_BASE_VA`), or R-3 silently hangs a second domain reused at
the same VA — a hang that looks exactly like a rung result.

**CHECK IT, DO NOT ASSUME IT — the default collides.** `DOMAIN_BASE_VA` defaults to **`0x10000`**,
so anything built without setting it lands on the same entry. Measured 2026-09-05: **24 of 40
committed `.dom` files enter at `0x10000`**, including every frozen `R20-*` draw and both SLT
domains. Two of those in one boot is a silent hang attributed to the second domain.

One line, before every multi-domain bake:

```bash
for f in <the .dom files for this boot>; do
  printf '%s %s\n' "$f" "$(llvm/cmake-build-debug/bin/llvm-readelf -h "$f" | awk '/Entry point/{print $NF}')"
done | sort -k2 | awk '{if($2==p)print "COLLISION: "$1" and "q; p=$2; q=$1}'
```

**When a frozen artifact collides with the control, RELINK THE CONTROL.** `k800` is rebuilt for
every image and its VA is irrelevant to its job; a frozen repro is the one thing that cannot be
rebuilt. On 2026-09-05 this was nearly resolved the other way — as "boot the frozen image with no
control, or skip it" — and neither was the real choice.

## 4. Classify — three things are NOT results

Read the **last marker** in the run-scoped transcript, never "did not return":

| Evidence | Meaning |
|---|---|
| `SQ: obs=<n>` / `RESULT … retval=` | a result — record it |
| `SQ: G/enter` present, no `H/return` | **NOT proof of entry** — see below |
| `ENT1` present, no `ENT2` | control left M-mode: the DOMAIN owns the wedge — a **real** result |
| `ENT0` present, no `ENT1` | died in the monitor's `call_domain`, before the switch |
| no `SQ: G/enter` (ends at `SHA5:`) | **entry stall** — the domain never ran; says nothing about the code |
| no boot banner / JTAG errors | infra — retry |
| `ConnectionError`, HTTP 5xx on connect | **console/web-UI outage** — not a board fault |
| a SILENCE end whose run logged `[fpga-lease] … renew failed` (and often `LOST (no_lease)`, `BadNamespaceError`) | **the console host's network dropped**: infra, not a reading, and never evidence about the bitstream. Check the host's network log at the last byte before blaming the seal (I-18: three "rvbase silences" were Wi-Fi drops, retracted) |
| connect OK but **zero** UART bytes all run | **AMBIGUOUS** — dead firmware *or* dead UART relay |
| GUI terminal shows only `?`/mojibake, no text | **web-UI fault** — not board output, not a baud problem |
| `Proxy Error … Error reading from remote server` | the GUI is **rebooting** — transient, wait and retry |

**`SQ: G/enter` does NOT mean the domain entered.** It is printed by the HOST
(`sqlite_host.c`, the `mark("SQ: G/enter")` immediately before `call_dom`) *before* it calls in, and the monitor's `call_domain`
(`sbi_capstone.c:838`) was uninstrumented until 2026-08-05 — every `SHA*`/`ECSZ` tag belongs to
the region-share path. So "G/enter then silence" was consistent with dying in `call_domain`, in
the domain switch, at the first instruction, in the carve loop, or in cap-init, and calling it
"entered and wedged — a real result" was an unattributed guess. Use **`ENT1`** (about to leave
M-mode) and **`ENT2`** (domain returned) instead; for a ladder rung the equivalent entry proof
is **`SHA6`**, whose absence means it died in the FIRST region share, before entering.

`SHA5` last does **not** by itself mean an entry stall: a domain that enters and wedges
immediately also leaves `SHA5` last. **Distinguish on `SQ: G/enter`.**

A wrong *value* is a result too, and a valuable one — it is bisectable where a hang is not.

**Entry stalls (R-16) were FIXED IN SILICON on 2026-08-04** by `caplifive_fixed_forward.bit`
(capability operand forwarding, `capstone-ariane 7aac52f93`) — as was R-14, the same defect.
Keep the row above: the classification still governs every run, and the failure returns if the
board is reflashed to a bitstream without that fix. `capstone/tests/fpga-repros/R16-entry-stall/`
checks a bitstream in one boot. If you *do* see an entry stall, suspect the bitstream first.

**If it recurs, retrying the same binary is futile — it was per-image.** REDRAW instead:
rebuild with a harmless constant varied (e.g. a different compiled-in default stage) so the
code under test is byte-identical across draws. Always `sha256sum` the set and abort if any
two match.

## 4b. Waiting for a run to finish

**Do not spawn a second task to poll for something the runner already reports.** The background
run notifies on its own completion; a separate waiter duplicates that and can fail in ways the
runner cannot. Five such waiters ran 7-11 minutes each and never exited.

If you do need to wait (polling something outside the harness), use
`bash capstone/tests/wait-run.sh <logfile> [max_s] [stall_s]`, which cannot hang. Hand-rolled
`until grep ...; do sleep; done` loops have failed twice over, both worth naming:

* **The terminal pattern assumed the run reaches its LAST arm.** `<-- TEST 3/3` never appears
  when arm 1 wedges — and the driver stopping there is *correct*, "everything after this is
  lost". So the waiter hung precisely on the runs that carried the most information.
* **It grepped for a string never written to that file.** `EXIT=$?` goes to the task's stdout,
  not into the driver log being polled, so the pattern could not match at all.

Key on markers the driver emits on EVERY exit path — `BOARD_RELEASED`, `preflight BLOCKED`,
`Traceback`, `GUEST_RC` — and bound the wait two independent ways (no log growth for N seconds,
plus a hard cap), so a future pattern mistake degrades into an early exit rather than a hang.
Watch **log growth**, not process exit: a hung driver never exits.

## 5. Release the board, always

Lock → power-cycle → run → **power off + unlock in `finally`**. The drivers do this via
`safe_cleanup.release_board`.

* **Never `kill -9` a runner.** It orphans the server-side GDB session in `error`; every
  later run then times out before `load_image`, and it survives a power cycle. Only
  `gdb_stop()` clears it.
* Signal by **verified PID**, never a bare `pgrep -f <pattern>` — that matches your own
  shell, and once matched an editor with the script open and closed it.
* Confirm `gdb_state` is `idle` before blaming the board.

### The board looks dead: OpenOCD cannot claim the JTAG adapter

Symptom — every `gdb_start` fails server-side and `cold_boot` burns all three retries with
`timed out waiting for event 'gdb_state'`:

    [GDB] Start failed: OpenOCD exited during GDB startup (code 1)
    Error: libusb_claim_interface() failed with LIBUSB_ERROR_BUSY
    Error: unable to open ftdi device ...
    Error: [riscv.cpu] Unsupported DTM version: -1     <- CONSEQUENCE, not a second symptom
    Error: [riscv.cpu] Could not identify target type. <- likewise

**The FPGA is usually fine** — check the UART, which will show a clean `Hello World! …
booting!`. Only JTAG is unavailable.

**RECOVERY, and run it in this order:**

1. **Clear every switch to 0**, bit 7 first. `sw[0]` takes the console TX away from the 16550 on every
   bitstream (and `sw[1]` triggers a dump on tracer bitstreams), so an aperture walk can leave the console taken.
2. `gdb_stop()` — documented to terminate OpenOCD on the host.
3. **A real power cycle**: off, settle ~6 s, on, settle ~12 s. Not `POST /api/reset-board`,
   which succeeded and changed nothing.
4. **`gdb_start()` as a PROBE.**

**Step 4 is the only step that answers anything.** Steps 1-3 all report success whether or
not the adapter is free. `gdb_stop()` taking `gdb_state` from `error` to `idle` looks exactly
like a recovery and is not — the next `gdb_start` goes straight back to `error`. **Clearing
state is not clearing the device.**

**Probe with the board POWERED ON.** With power off there is no DTM, so `gdb_start` fails
whether or not the FTDI is free, and it fails with the same two trailing lines. A probe taken
with power off cannot separate *"USB is busy"* from *"there is no target"*, and reading its
failure as evidence about the adapter is a wrong verdict.

**Honest limit on this recipe:** when it first worked, switches were cleared AND a full power
cycle was done in the same attempt, so **which step recovers it is not established** — an
earlier attempt with `gdb_stop` + `reset-board` + power-on (no switch clear, shorter settles)
did NOT recover it. If you hit this, consider varying one step at a time and recording which
one worked; nobody has done that yet.

If it survives all four steps, the adapter is genuinely held by another process. Check
`user_count` for other sessions, then it needs host-side intervention — killing the stale
OpenOCD on the board server — which the socket.io/HTTP surface does not expose.

`/tmp/capstone/recover_full.py` implements the sequence.

## 5b. After a RE-FLASH: the memory map may have moved

A new bitstream can change the reserved capability-memory constants, and the device tree must
match or Linux dies in early init — every boot, at the same point, just after
`riscv-intc: 64 local interrupts mapped`. It looks identical to a dead board.

On 2026-08-05 the 65536-node bitstream moved `CAP_TAG_MEM_BASE` from `0xBC3C_0000` to
`0xBC2D_2D2D`; the DTS still said `0x3c3c0000`, so Linux was handed ~971 KB of shadow-tag memory
as RAM. Two boots were spent before the map was suspected, and **extending the boot window only
hid it** — the window must stay fixed so a stall reads as a stall.

So after any reflash:

1. Read `CAP_TAG_MEM_BASE` from `capstone-ariane/core/include/ariane_pkg.sv` **at the bitstream's
   commit** (`git show <commit>:core/...`), or run `calculate_memory.py`.
2. Set `reg = <0x0 0x80000000 0x0 (BASE - 0x80000000, page-aligned down)>` in
   **`configs/caplifive.dts`**. There is no top-level `caplifive.dts` -- the "both" that
   matters is that the file exists once in EACH of the two buildroot checkouts,
   `capstone/caplifive-buildroot` and `capstone/caplifive-system/sw/buildroot`, which are
   separate trees on disk (different inodes) cloned from one repo. The board build reads the
   second; keep them in step or a `git status` in the other will contradict the DTB.
3. Verify the value is in the **built firmware's DTB**, not just the source.
4. Also update `FPGA_BITSTREAM` — the drivers hard-stop on a mismatch, which is the gate working.
5. **Identify the new silicon by BEHAVIOUR in the first session**: run an instruction or CSR that only the new
   RTL has, pre-registered as "returns on the new bitstream, traps on the old one". `nv_bitstream_name` is the
   server's memory of its last flash, not a readback from the FPGA. An acceptance list of unchanged workloads
   reads identically on both bitstreams. On 2026-10-02, all ten R-43 rows passed and none could tell
   `36a641e0b` from `8f6a0af98`. A one-instruction domain reading csnodefree (CSR 0xFC4) settled it: it
   returned 0xFFCD, where the old RTL raises illegal instruction.

Full recipe: `docs/ref/HOW-TO-LAUNCH-ON-FPGA.md`.

## 6. Before concluding the hardware is broken

Rule out the harness first. On 2026-08-02 the large majority of apparent board failures were
self-inflicted; the same firmware file was declared dead six times, then booted five times
with no rebuild in between. The discriminator that settled it: the variable was the harness,
not the firmware — diff what actually changed on our side before spending a rebuild or a
reflash.

**A CONTROL THAT FAILS THE SAME WAY TWICE IS THE HARNESS, NOT THE 1-IN-5 FLAKE.** The control
fails on its own roughly 1 boot in 5, so one failure is genuinely a void boot worth retrying.
But that flake is an entry stall — it varies. **Two boots whose control dies with an identical
signature are a variable you introduced**, and retrying spends a second boot to learn nothing.
Diff the driver log of the failing boot against the last boot whose control PASSED and read
forward to the first line that differs; on 2026-08-20 that line was
`[s07] early halt control failed (ActionTimeout) -- no verdict, and the run continues`, an
optional pre-run diagnostic that timed out with the core left HALTED, after which every stage
timed out at `SQLITE_STAGE_TIMEOUT` and read exactly like a wedge.

Generalising, because this is the expensive half: **an optional diagnostic must never be able
to cost a boot silently.** Anything that halts the core, drives the switches, or opens GDB
before the arms run has to either prove it put the core back — the shell answering is the
proof — or abort the boot loudly. "No verdict, and the run continues" is fail-OPEN, and a
fail-open pre-run step converts itself into N false wedges. When a diagnostic has already
answered its question in an earlier boot, turn it off rather than re-running it.

**THE BOOTROM BANNER IS THE FIRST DISCRIMINATOR. Check it before suspecting anything you built.**

The FPGA bootrom prints, on power-on, BEFORE the JTAG firmware load:

```
Hello World!
Hit any key to enter update mode .. booting!
init SPI / SPI initialized! / initializing SD...
```

In a healthy run this appears at UART events ~25-28, ahead of `emit gdb_start` and well ahead of
`monitor load_image`. **It is emitted before your firmware is written to DDR, so if it is
ABSENT the fault is upstream of everything you built** -- device tree, `.dom` staging, monitor,
`.c.S` regeneration, branch, image size. Do not bisect a build against it.

    grep -c "Hello Wo" <run.log>     # 0 with power-on in the log => board/console serial fault

On 2026-08-05 a session went from "the board will not boot" through a bitstream reflash, two
device-tree reverts, a firmware rebuild and a monitor bisection before anyone checked this. The
banner was absent the whole time; the console was at fault, which the board owner confirmed.

**Check the console is actually up before diagnosing anything.** On 2026-08-05 the backend
returned **HTTP 502** and a session was spent diagnosing "the board will not boot" — reflashing,
reverting the device tree, rebuilding firmware, bisecting the monitor — against a console that
was not talking to the hardware at all. The board owner confirmed it was a web-UI error.
`connect()` now names this explicitly, but check it first whenever runs stop reaching the board:

```bash
curl -s -o /dev/null -w '%{http_code}' "$FPGA_URL"      # 200 = up; 5xx = outage, stop here
```

**A run that connects but receives ZERO UART bytes does NOT prove the firmware is broken.**
That is the failure mode that misled the same session. Silence is equally consistent with a
console whose UART relay has failed while its HTTP side still answers — and it looks identical
from the GUI, so "the user sees nothing either" is corroboration of nothing. Before blaming an
image, establish that the console can carry UART at all: the connect-time replay of the previous
boot (~548 KB) is the cheap positive control — if even that is absent, suspect the console.
**Garbage in the GUI terminal is a WEB-UI symptom here, not board output.** When the console
shows only replacement characters / mojibake and no readable text, that has been the web UI
failing — confirmed with the board owner 2026-08-05. Do NOT read it as a baud-rate or
clock-frequency mismatch and do not go editing `current-speed`/`clock-frequency` in the device
tree over it; that is a wild-goose chase this session started. (A short undecodable prefix at
the very start of a *working* session is separate and harmless — the console replays the tail of
the previous boot on connect. The signal is mojibake *instead of* boot text, not *before* it.)

The proxy sits in front of the console, so during a GUI restart you get an Apache
`Proxy Error … The proxy server received an invalid response from an upstream server` /
`Error reading from remote server`. That is the GUI coming back up: wait and retry, do not
diagnose hardware, do not reflash. Same for a 502 that clears on its own.

**NEVER call `console.trace_dump()` — it hangs the board hard.** Measured 2026-08-05 on a
wedged core: `trace_result` never arrives, the wait expires, and the board is left needing
manual recovery. It cost a reflash. The function is still in `fpga_console.py` and reads like
exactly the instrument a wedge investigation wants, which is precisely the trap. Same caution
for the GDB tab: an orphaned session wedges every later run and only `gdb_stop()` clears it.

**Do NOT scan a raw UART transcript with `grep` — use `python3` byte search.** `grep` here is
`ugrep`, and on a transcript containing control bytes it prints **nothing at all** — not `0`,
no output whatsoever — and exits 1, for a string a byte search finds repeatedly. Reproduced on
this session's own data:

```
$ python3 -c "d=open('/tmp/capstone/boot30-raw.txt','rb').read(); print(d.count(b'SQ: obs='))"
4
$ grep -c "SQ: obs=" /tmp/capstone/boot30-raw.txt     # prints NOTHING, exit 1
```

An empty output is worse than a silent zero: it reads as "absent" *and* as a failed command. Same family as the `awk strtonum` returning 0 and the
hex-constant-emitted-in-decimal incidents.

```python
python3 -c "d=open('/tmp/capstone/bootN-raw.txt','rb').read(); print(d.count(b'RESULT'))"
```

Verdicts taken from a driver's own stdout summary are unaffected — the runners parse run-scoped
text with Python regex. This applies to hand-grepping the raw capture.

**Bitstream re-flash is ask-first, always.**

## Re-flashing a bitstream

**Two stores, and using the wrong one wastes a session.** The console keeps boot images and
bitstreams separately:

| store | endpoint | holds | wrapped in our driver? |
|---|---|---|---|
| images | `/api/images/upload` | `fw_payload.bin` | YES — `upload_boot_image()` |
| **bitstreams** | `/api/bitstreams/upload` | `.bit` | **NO — deliberately not wired** |

`flash_bitstream(name)` names a **server-side** bitstream. So:

* **If the `.bit` is already server-side** (most are — the board owner puts them there), no upload
  is needed and a flash is a few lines. `caplifive_s10fix_80843404c.bit` and ~25 others are there.
* **If it is only local, our driver CANNOT put it there.** `upload_boot_image()` will happily
  accept an 11 MB `.bit` and file it under **images**, where `load_image` JTAG-loads to
  `0x80000000` as firmware — a hazard sitting next to the `fw_*.bin` files, and the flash then
  has no such name to resolve. Use the GUI Bitstream Manager or ask the board owner.

**Sequence, in this order.** Each step exists because skipping it has cost a session:

```python
c.power(True); time.sleep(15.0)      # POWER ON FIRST -- a cold board races the JTAG programmer:
                                     # flash_state -> error in ~1 s with NO SPI write
c.lock()                             # the flash takes ~90 s; auto-shutdown is 600 s
c.flash_bitstream(NAME)              # server-side name
c.power(False); time.sleep(8.0)      # POWER CYCLE IS MANDATORY -- the flash writes SPI only, the
c.power(True);  time.sleep(15.0)     # FPGA keeps the old config until it reconfigures at power-on.
                                     # Skip it and the DTM comes up IDCODE 0x00000001.
rb = flash_state["nv_bitstream_name"]   # RE-READ. Never trust the call.
```

**Re-read on the SAME `FpgaConsole`, or `close()` it first.** Every `FpgaConsole.connect()` takes
the local flock on `/tmp/capstone/.board.lock`, and a second instance in the same process cannot
get it while the first holds it (`BlockingIOError` → "another board session holds"). On 2026-09-24
a reflash script opened a second connection for the readback: the flash had completed, but the
verification died and the result was unverified until a separate read. It is the same class as
`run-board-ladder.sh` deadlocking against its own driver (2026-09-22). And if the script ends with
`os._exit()` (the socket thread otherwise keeps Python alive), `print(..., flush=True)` the readback
first, or `os._exit` discards it on a pipe and only the exit code survives.

**Reading the resident name is itself a trap, twice over.** `_current_state()` returns only the
`state` field and **drops `nv_bitstream_name`**; and registering the event handler *after*
`connect()` misses the initial state burst. Both return `None`, which is indistinguishable from
"a non-Capstone design is resident" — so both read as a failed flash that actually succeeded.
Register the handler **before** connect, take the full payload, and settle before reading.

**After any re-flash, before trusting a result:**

* **Check whether the memory map moved** — `CAP_TAG_MEM_BASE` / `CAP_REVNODE_MEM_BASE` in
  `capstone-ariane/core/include/ariane_pkg.sv` **at the new bitstream's commit**. If it moved,
  update `reg = <...>` in `configs/caplifive.dts` -- in BOTH buildroot checkouts, `caplifive-buildroot`
  and `caplifive-system/sw/buildroot`; there is no top-level `caplifive.dts` -- and verify in the built
  DTB. (`git show <commit>:core/include/ariane_pkg.sv` answers this in seconds and is worth doing
  every time — it cost two boots once.)
* **Pass `FPGA_BITSTREAM` explicitly per run** while experimenting. The drivers' defaults go stale
  and a stale default burns a launch on a HARD STOP; update them once, after the experiment
  settles on a resident image.
* **Name the bitstream in every recorded result.**

**Only `run_ladder_perf_fpga.py` flashes** (gated on `FPGA_ALLOW_FLASH=1`). In
`run_base_bare_fpga.py` that same variable **bypasses the HARD STOP without flashing**, so the run
proceeds on the wrong silicon — do not set it there expecting a flash.

## Reporting a result

State which arms were **reachable**, not just which failed — an entry stall biases *which
constructs can be measured at all*, so "arm X fails and arm Y does not" is unsupportable
unless Y actually entered. Quote the control's verdict alongside every result.

**Name the bitstream in any result you record.** R-14 and R-16 were both fixed by a reflash on
2026-08-04, which invalidated every board measurement taken before it. A result without a
bitstream is not re-checkable later.
