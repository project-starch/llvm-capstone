# b5b2-sstc-full-2026-12-02: Sstc and the time CSR on the Full arm, on the rtl lane's experiment seal (PREREG)

Runtime lane, 2026-12-02. Written before any boot of the Full experiment seal and before this kit's twin replay is
read. It is the Full counterpart of b5b2-sstc-plain-2026-12-01; the lead asked for Sstc, measured.

## The seal, and what it changes

The seal is the rtl lane's crevoke-sstc-exp eb0eed044, sealed as a named experiment (lane record 6a09f19357fb):
caplifive_…-r80-r77-crevx-sstc_eb0eed044.bit, sha256
3e1a57b06efd52cda16fbd28f0e26caa57d0faddf515c17519eae3c0ac5b07ba. The fallback is b42c8c644. It carries two changes
against b42c8c644:
- **The hardware time CSR and Sstc,** the same lines as the Plain experiment (c2733742c).
- **The one-pass CREVOKE (L3, chunk 15)** and its boundary-check fix.

So the step b42c8c644 → this seal is NOT a single variable on Full. The step that isolates Sstc here is the DTB step
(b)→(c). The rtl lane's session on this seal checks its functions first (crevcost ids and checksums, window arms,
corrupt-pointer arms, sstc.S). **A miss there voids these readings too.**

## The configurations, on the same images

| | bitstream | DTB riscv,isa | images |
|---|---|---|---|
| (a) | b42c8c644 | rv64imafdc | the campaign's CF rows (no new boot) |
| (b) | the experiment seal | rv64imafdc | the campaign's CF-B5TL1-<g> payloads, unchanged |
| (c) | the experiment seal | **rv64imafdc_sstc** | CFs-<g>: the campaign's SP-B5TL1-<g> overlays with only the DTB changed |

**What "only the DTB changed" means, checked.** CFs-<g>'s kernel Image differs from the campaign CF-B5TL1-<g> Image in
15 byte runs. All of them lie inside the two copies of the version string (0xc456ed, 0x109d9c3) and the GNU build-id
note (0xcb6558). The overlays' overlay-files.sha256 are equal, and the firmware carries FW_FAST_RDTIME.

| image | sha256 | bytes |
|---|---|---|
| CF-B5TL1-g4mk (a, b) | e82d42ebe558cb18ba37eb63983fda8dc1b59902712dbdddb5d7a219244ec9ef | 19,565,064 |
| CF-B5TL1-g1b (a, b) | 592d6e9bef95d83c51408fe739fb4a70b629dd2b1cf47525a388871360ed2f2b | 19,565,064 |
| CFs-g4mk (c) | eb31fbee148268c56785054315256e17e27eef832bcd7aba74dfca03da919bd9 | 19,565,064 |
| CFs-g1b (c) | 2c76f0e22ed9de2400e0a699fb61b650587051abc838d1875809ac6070f51489 | 19,565,064 |

## Twin replay (before any boot)

CFs-g4mk runs on qemu-crv by camp-twin.sh's recipe with `sstc on`, so run-trap-q-long.sh and boot-long.py pass
`-cpu rv64,sstc=true,…`. Required before any boot:
- QSTEP-END rc=0;
- grade-spec-chain-v2 (g4mkroot) PASS, with every hash equal to the twin's;
- the kernel's "Timer interrupt in S-mode is available via sstc extension".

This is read into an amendment.

## The session (proposed)

It runs on the board that holds the rtl lane's experiment session, after that session's functional gates and cost
images, with the seal still resident. The boots are **(b) CF-g4mk, (c) CFs-g4mk, (b) CF-g4mk, (c) CFs-g4mk, (b) CF-g1b,
(c) CFs-g1b**, then the flash back to b42c8c644.

On the raw capture:
- every boot's OpenSBI extension line names sstc;
- the kernel's Sstc timer line is present in (c) and absent in (b).

A configuration-check failure stops the session. The read gate and grading are the campaign's.

## Predictions (before any reading)

- **F1.** Every boot passes, and every hash equals the twin's.
- **F2.** (c) is faster than (b) on every stage, by 0.0-1.0 %. This is the kernel-side Sstc part only: Linux programs
  stimecmp itself instead of an SBI call per tick. The time CSR is in both (b) and (c).
- **F3, no band:** (b) against (a). It mixes the time CSR, OpenSBI's stimecmp, and the one-pass CREVOKE on the SPEC
  stages' length-1 runs. It is reported as read, attributed to none of them.

## Does not establish

- Sstc's whole gain on Full, because of the confound above. The Plain kit reads the whole gain on Plain.
- Any campaign row: the seal is an experiment.

## Amendment 1 (runtime lane, 2026-12-02): the twin replay read; the chaining; before any boot

**Twin: PASS, as required.** CFs-g4mk ran on qemu-crv by camp-twin.sh's recipe with `sstc on`, so the CPU string is
`-cpu rv64,sstc=true,x-capstone-trap-route=true,…` (boot log trapk/run-sstc-CFs-g4mk). In that run:
- **Firmware.** OpenSBI prints `Boot HART ISA Extensions  : time,sstc`.
- **Kernel.** It prints `riscv-timer: Timer interrupt in S-mode is available via sstc extension`.
- **Grade.** grade-spec-chain-v2.py with g4mkroot reads PASS: specdiff 1/1, 557 hashes, 0 differing from the Plain
  campaign twin's. No OOM or kill line.
- **The kernel-line check separates the configurations.** The sstc=false CF250 twin's log carries that line 0 times.

**The chaining.** The rtl lane wrote it into its 5 Dec pre-registration.
- Its experiment session ends without its flash-back, and this session runs next on the same board with the seal
  resident.
- On any functional-gate miss there, this session does not run; the board lane reports the miss here first, and the
  board returns to b42c8c644 at the rtl session's end.
- This session ends with the flash back to b42c8c644.
