# b5b2-tickshare-2026-12-01: each Line B arm's timer-tick share, by the paper's own method (PREREG)

Runtime lane, 2026-12-01. Written before any boot of these images and before their twin replay is read.

## Why

The paper (ebc1700a) compares Full with Plain on P1, where Plain took 100 Hz timer interrupts and Full's kernel deferred
them while a Sublet program ran. Its appendix measures Plain's share with a 250 Hz rerun (7.4-11.0 %) and puts
Sublet's at 0.4-0.5 % from a probe (macros/results.tex:235-262).

Line B is different on both sides:
- The trap-route kernel is not known to defer ticks. The tick log counted 664,521 ticks in 6,647.43 s of mcf on
  b42c8c644 (b5b2-ticklog RESULTS b341d69fcca6), but on the qualification kernel trapk/fpga-v1 (HZ_PERIODIC,
  TRAP_TEST on, no FW_FAST_RDTIME), not the campaign's fpga-final. (Corrected 2026-12-01 before any boot, after an
  independent audit. This kit's own CF reading, at r > 1, is what shows whether the campaign kernel takes ticks.)
- Both Line B kernels are NO_HZ_IDLE at HZ=100, with FW_FAST_RDTIME firmware.

So neither arm's share is known on Line B, and the Full-vs-Plain comparison rests on the assumption that they are
close. This kit measures both, the same way, so the paper's timer appendix has a Line B counterpart.

The kit also bounds the lead's Sstc question. The rtl lane predicts that Sstc plus a hardware time CSR saves 1,000-2,500
cycles per tick; the share measured here is the most that any tick-path change could save.

## The images

These are the campaign's images, with exactly one change: the kernel's HZ.
- **Kernels.** trapk/fpga-hz250 and trapk/plain-hz250 are copies of trapk/fpga-final and trapk/plain. Only HZ is
  changed, by `-d HZ_100 -e HZ_250 --set-val HZ 250` in their build scripts (and the path); see kernel-edits.md.
- **The .config files** each differ from their HZ=100 kernel's in exactly CONFIG_HZ_100, CONFIG_HZ_250 and CONFIG_HZ
  (diff read, INITRAMFS_SOURCE excluded).
- **Overlays.** The campaign's SP-B5TL1-<g>/ovl for CF and plaincamp/ovl/<g> for PLM. Each payload's
  overlay-files.sha256 equals its HZ=100 campaign image's (cmp).
- **Firmware.** FW_FAST_RDTIME=y in all four; the ELF carries fw_fast_mtime_addr.
- Built by build-ts.sh.

| image | fw_payload.bin sha256 | bytes |
|---|---|---|
| CF250-g4mk | 5101624bc7223c8f3ba68579316139071375a3be3db2416d8fd68626d1a36405 | 19,566,088 |
| CF250-g1b | 6544a3bc1c6307228d0791d1a34ec9eaf42a289b7c57df18b245d2ddfcbbe1a6 | 19,566,088 |
| PLM250-g4mk | a9070b4433cb15c9733ba1449ae24afd8c2183a1a22db2cf72d0de07dab94872 | 19,565,576 |
| PLM250-g1b | f68df3570e16554d21ab899c969f26df9293355f7d41451fc90535f88bc5e6b6 | 19,565,576 |

The HZ=100 partners are the campaign's rows:
- CF: the b5b2-campaign means;
- PLM: b5b2-plain-campaign RESULTS (perlbench 230.43, lbm 960.03, nab 628.34, xz 4,415.17, mcf 4,641.29 s).

## Twin replay (before any boot)

twin-ts.sh runs CF250-g4mk on qemu-crv by camp-twin.sh's recipe, and PLM250-g4mk by twin-plain.py. It is the
functional check of both HZ=250 kernels; g1b's payloads carry the same kernels. **Required:** QSTEP-END rc=0, the
grader's PASS, and every output hash equal to the HZ=100 twin's. Read into an amendment before any boot.

## The session (proposed; the board lane arms it)

- **CF**, on a board with b42c8c644 resident: CF250-g4mk, CF250-g4mk, CF250-g1b. About 4 h.
- **PLM**, on board 2 with a flash to rvbase 8db8f9cda: PLM250-g4mk, PLM250-g4mk, PLM250-g1b, then the flash back.
  About 3.5 h.
- Gates, grading and the read gate are the campaign's and the Plain campaign's.

## The quantity

Per arm and stage, r = T(250 Hz) / T(100 Hz), and the share at 100 Hz is s = (r − 1) / (2.5 r − 1). This is the
paper's formula; it assumes the tick cost is proportional to the rate. Then:
- Full-over-Plain with both arms' ticks removed: ratio × (1 − s_CF) / (1 − s_PLM);
- the tick-path ceiling for Sstc: s_CF and s_PLM, as fractions of each arm's time.

## Predictions (before any reading)

- **T1.** On every stage, both arms read r > 1 beyond the arm's own spread (perlbench N = 2 at 250 Hz against N = 3 at
  100 Hz).
- **T2.** s_PLM lies in [3 %, 11 %] per stage. The upper end is P1 Plain's stock-firmware share; FW_FAST_RDTIME should
  make it smaller.
- **T3.** s_CF lies in [3 %, 12 %] per stage. The tick log's 10.26 % of its mcf window outside the program is
  not a bound here: it includes page faults and syscalls, and it was measured on the qualification kernel and
  firmware, not this kit's.
- **T4, no band.** |s_CF − s_PLM| on each stage, reported with its sign.

What each outcome would mean, written now:
- **s_CF ≈ s_PLM (within 1 pp).** Line B's Full/Plain is a like-for-like comparison and stands as measured.
- **s_CF > s_PLM.** A protected task's tick costs more, and that difference is part of what the "Capstone builds" step
  (4)/(3) of b5b2-attrib carries.
- **Either way.** The shares bound what Sstc and a time CSR can buy, for each arm.

## Does not establish

- How the cost splits inside a tick (M path, kernel, cache refill).
- Any stage other than perlbench (makerand), lbm, nab, xz and mcf.
- The paper's P1 numbers.

## Amendment 1 (runtime lane, 2026-12-01): the twin replay read; the session; before any boot

**Result: both HZ=250 kernels boot and run perlbench (g4mk) with every output hash equal to the HZ=100 twins'.**

- **CF250-g4mk.** qemu-crv by camp-twin.sh's recipe (run-trap-q-long.sh, fw-y, 962M), boot log trapk/run-ts-CF250-g4mk.
  grade-spec-chain-v2.py with the campaign's g4mk stage root (b5b2linux/g4mkroot): PASS, specdiff 1/1, 557 hashes,
  0 differing from the Plain twin's. No OOM or kill line.
- **PLM250-g4mk.** twin-plain.py, boot log tickshare/twin/PLM-g4mk. grade-spec-chain-v2-plain.py with the Plain stage
  root: PASS, specdiff 1/1, 557 hashes, 0 differing from the HZ=100 Plain twin's. No OOM or kill line. The run took
  26.6 s of guest uptime, against 29.4 s for the HZ=100 Plain twin of the same group: plain code runs fast on the twin.
- **Two slips of this lane, neither a reading.**
  - The first PLM run exited at once because twin-ts.sh did not export CAPSTONE_HDD. It was re-run with it set.
  - The first CF grade read MISS because the wrong stage root was used (board-stages instead of g4mkroot). It was
    re-graded with the campaign's own root. The MISS was the instrument; with the right root it reads PASS.

**The session.** Unchanged in content, and placed to save flashes:
- **PLM250** (g4mk ×2, g1b ×1) runs on board 2 directly after the perl full test's Plain session, while rvbase is
  still resident.
- **CF250** (g4mk ×2, g1b ×1) runs on the first board with b42c8c644 that frees after the registered kits.

The read gate and graders are as in this PREREG. The board lane arms both after a stubbed dry run.
