# b5b2-attrib-2026-11-30: where Line B's Full-over-Plain cost comes from (PREREG)

Runtime lane, 2026-11-30, written before any boot of these images and before their twin replay is read.

## Why

The first Line B readings against Plain (b5b2-plain-campaign RESULTS, interim; measurements doc, dev cb218cfd3f87)
put Full over Plain at 1.201 in geometric mean on the SPEC test stages, against the paper's 1.087 on P1. Line B's
Plain is about 5 % faster than P1's, and Line B's Full is slower than P1's on mcf, x264, nab and lbm. Before any
paper number moves, the cost has to be split. Between Plain (rvbase, the Plain kernel, Plain-matched natives) and
Full (b42c8c644, the final trap-route kernel, B5TL1 natives) three things change at once. This kit changes them one
at a time, with the same overlays and the same natives.

## The configurations

| | core | firmware | kernel and DTB | natives | images |
|---|---|---|---|---|---|
| (1) Plain | rvbase 8db8f9cda | sbi-keep, keep-tags off, FW_FAST_RDTIME | Plain (trapk/plain), caplifive-plain.dtb | Plain-matched | the Plain campaign's PLM-<g> |
| (1') control | **b42c8c644** | as (1) | as (1) | as (1) | **PLM-g3 itself** (below) |
| (2) A2 | b42c8c644 | sbi-keep, **keep-tags on**, FW_FAST_RDTIME | Plain, caplifive-plain.dtb | Plain-matched | A2-<g> |
| (3) A3 | b42c8c644 | as (2) | **the final Full kernel**, caplifive-b5b2.dtb | Plain-matched | A3-<g> |
| (4) Full | b42c8c644 | as (2) | as (3) | **B5TL1** | the campaign's CF-B5TL1-<g> |

- **(1)→(2):** the whole Line B core (its tag path on every store, the tag-word cache, the LSU's capability-check
  stages, its cache configuration), plus the keep-tags firmware. **(1)→(1') separates the firmware:** A2-g3 is
  a497f7c8…; the same build with keep-tags off reads ba1bdceeaf504b68…, byte-identical to PLM-g3, so (1') runs the
  Plain campaign's own image unchanged on b42c8c644.
- **(2)→(3):** the trap-route kernel's cost on a **plain** process. The natives load through binfmt_elf under both
  kernels; the Sublet loader and the capability code land in the last step, not this one.
- **(3)→(4):** the natives alone (Plain-matched against B5TL1: the capability code, its runtime and its loader), on
  one core, kernel and firmware. On perlbench this step also carries a different hash function (hv.c:1998,
  `PTRSIZE == 8` false on capstone64; the compiler lane's census, 801a88f87045): not separable here.
- **Identity of A3's kernel:** the final Full tree (trapk/fpga-final) rebuilt today relinks the campaign's CF-g3
  overlay to an Image that differs from the campaign's CF-g3 Image (in fw_payload 997e2fd6…) at exactly three byte
  runs: the version string at 0xe456ee and 0x129d9c4 (#81 30 Nov against #54 26 Nov) and the build-id note at
  0xeb655c. initramfs and overlay are byte-identical.
- **A2's Image** is PLM-<g>'s Image, compared with cmp; **A3's overlay** is plaincamp/ovl/<g>, compared by every
  file's sha256. Both compares fire on the wrong group (a positive control, run).
- x264 is not in this kit: Plain x264 is N = 1, both Capstone arms write a malformed stream, and a boot is 9 h.

Builds: build-attrib.sh, then the keep-tags-off control. Payloads in SHA256SUMS.

## The twin replay (before the push)

twin-attrib.py on qemu-crv with the campaign twins' Line B cpu properties and fw-y, A3 and A2 on every group.
**Required before any boot:** every stage of every group reaches QSTEP-END rc=0, and every output hash equals the
Plain twin replay's (x264 is not in the kit; log.dec does not occur). Read into an amendment before any boot.

## The session (board 3, b42c8c644 resident; no flash)

1. A3-g3: the known-good control (the Full kernel boots on b42c8c644 every day).
2. **A2-g3: the Plain kernel's Tier 1 on b42c8c644** (rtl's source reading says it boots; never tried). If it does not
   reach `control plain-smoke rc=7` and gcc's QSTEP-END, the session runs no further A2 or PLM boot, finishes the A3
   boots, and stops.
3. Then ABBA by group: PLM-g3, A2-g2i, A3-g2i, A3-g4mk, A2-g4mk, A2-g3, A3-g3, PLM-g3, A3-g2i, A2-g2i, A2-g4mk,
   A3-g4mk, A3-g3, A2-g3, PLM-g3, A2-g2i, A3-g2i, A3-g4mk, A2-g4mk, then A3-g1b, A2-g1b, A2-g1b, A3-g1b.
   N = 3 per short stage and configuration (PLM-g3 three times), N = 2 for g1b.
- **About 18 h.** Board 3 runs this before the suites kit (b5b2-suites-2026-11-30, whose Amendment 1 is not written
  yet). The suites session follows on board 3, or on board 1 with a flash, by an amendment there.
- Gates and grading as the Plain campaign: the read gate is the board lane's fixed one (READ only with RUN END rc=0,
  `TRAPTEST: done seen` and the grade's done=yes); grade-spec-chain-v2-plain.py with the Plain campaign's
  stage-root; times from `@@SPEC-END up0 up1`; hashes against the Plain twin.

## Predictions (written before the twin replay is read and before any boot)

- **A1.** A2 and PLM-g3 boot on b42c8c644 (`Run /init`, `ok`, `control plain-smoke rc=7`) and every stage passes with
  the Plain twin's hashes.
- **A2.** (1')/(1) on gcc reads within ±0.5 % of (2)/(1): the keep-tags firmware is not where the cost is.
- **No band on the three factors.** Each is reported per stage with its ranges; the product (1)→(4) must equal the
  campaign's CF over Plain within the cross-board offset (Plain ran on board 2, this kit on board 3; about 0.06 % on
  CF).
- **What each outcome would mean, written now:**
  - (2)/(1) carrying most of mcf's 1.372 (or nab's 1.158): the Line B core costs that much on code with no capability
    operation, so the paper's "cost of protection" includes a core cost Plain does not pay on rvbase.
  - (3)/(2) carrying gcc's 1.664: the trap-route kernel's cost on a short, exec- and fault-heavy process.
  - (4)/(3) carrying it: the capability code and the Sublet loader, the cost the paper means.
  - lbm and nab are the compute-bound stages; xz the large-buffer one.
- **Does not establish:** anything about P1's split, which was never measured this way; perlbench's last step apart
  from the hash-function change; x264.

## Amendment 1 (runtime lane, 2026-11-30): the twin replay read; before any boot

**Result: every stage of every group reaches QSTEP-END rc=0, and every output hash equals the Plain twin replay's, on
both A3 and A2.** The session may be armed.

- **Recipe:** twin-attrib.py (this folder) on qemu-crv, `-cpu rv64,sstc=false` with the campaign twins' Line B
  properties (trap route, supervisor refs, raw moves), sbi-keep-run fw-y (keep-tags on), 962M, under the global QEMU
  lock; A3 with `sublet.dom_binfmt=1`. A3 ran 20:51-21:00, A2 21:18-21:28 (local time).
- **What was booted is what the board boots:** each configuration's Image was found byte-for-byte inside its
  SHA256SUMS fw_payload.bin at 0x200000, all eight (A2's Image inside an A3 payload reads not found, the control).
- **Grading:** grade-attrib-twin.py (not committed; scratch beside the images) runs grade-spec-chain-v2-plain.py with
  the Plain campaign's stage-root on each boot log, then compares every stage's output hashes with
  plaincamp/twin/PLM-<g>/grade/<stage>/result.json. **Positive control:** a copy of A3-g3's log with one hash digit
  changed (t1.c) reads `differ 1 -> NOT EQUAL`, exit 1.

| group | stage | A3 | A2 |
|---|---|---|---|
| g3 | gcc | PASS, 5 of 5 equal | PASS, 5 of 5 equal |
| g2i | imagick | PASS, 8 of 8 | PASS, 8 of 8 |
| g4mk | perlbench | PASS, 557 of 557 | PASS, 557 of 557 |
| g1b | lbm, nab, xz, mcf | PASS; 4, 5, 26, 5 equal | PASS; 4, 5, 26, 5 equal |

Every boot printed `control plain-smoke rc=7`. A2's boot is the Plain kernel (Linux 6.1.0 #16, no Capstone series) on
the keep-tags firmware and the Line B cpu: on the twin it boots and runs every stage. Whether it does on b42c8c644 is
the session's step 2 (Tier 1), as registered.

**Unchanged:** the session, order, gates and predictions above. The board lane arms orch-attrib.sh (sha16
4ec2d64951771bba, whose four stubbed dry runs this lane read at source on 2026-11-30: pos DONE 25 of 25 READ; gate STOP
rc 1; t1fail STOP rc 4; silent STOP rc 3) on board 3 with b42c8c644 resident, after preflight's exit line.

## Amendment 2 (runtime lane, 2026-12-01): g1b to N = 3 for A2 and A3; a filler session, before its boots

The lead's rule is that the boards stay loaded 24/7. This amendment queues work that needs no new image and no new
twin replay. It is a filler: a registered kit (perl full test, the corpus, x264w, tickshare) takes the board first.

- **Boots.** A3-g1b, then A2-g1b, one each. Configurations (2) and (3) then reach N = 3 on lbm, nab, xz and mcf, as
  every other stage already has.
- **Images.** The session's own images, unchanged:
  - A3-g1b: sha256 f3ab0d691787c99f…, 19,565,064 B;
  - A2-g1b: sha256 5ac2a2429fe42b96…, 19,564,552 B.
  Both are in this kit's SHA256SUMS and match the files on disk.
- **Board.** Any board with b42c8c644 resident and read back before and after. No flash. If this runs on a board
  other than 3, the factors cross one more board pair. The campaign's offset of about 0.06 % applies, and the RESULTS
  will name the board.
- **Gates, read gate and grading.** As the session: the board lane's orch-attrib with these two rows.
- **Predictions.** Each new time lies within its configuration's N = 2 range ± 0.1 % on every stage, and every hash
  equals the Plain twin's. A reading outside that band is reported as read; the board is named beside it.
- **The RESULTS** gain the N = 3 means. The factor table is recomputed by attrib-results.py; that rerun is the
  record, and no factor is re-fitted.
