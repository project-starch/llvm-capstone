# b5b2-gcctrain-2026-12-01: gcc on train01 for Line B's three arms (PREREG)

Runtime lane, 2026-12-01, written before the images are twin-replayed and before any boot.

## Why

The lead's rule (2026-12-01): gcc is measured on **train** only, never on test. Line B's gcc rows so far are SPEC's
test input (t1.c, about 3-6 s): they stay as raw data and are not a reading of gcc. train01 is the paper's gcc footing
(one of SPEC's three train inputs, as P1 ran it; the paper's Fig. 8 gcc is train01). The rest of SPEC train stays at the
very end of the programme; this kit is gcc alone, by the lead's word.

## The arms

| arm | bitstream | kernel and firmware | image |
|---|---|---|---|
| CF (Full) | b42c8c644 | the final Full kernel (trapk/fpga-final), sbi-keep keep-tags on, FW_FAST_RDTIME | B5TL1's gcc native (f800e015…, the campaign's) |
| CS (+Spatial) | 14f2ef81a | the final +Spatial kernel (trapk/fpga-final-spatial), the same firmware | the same B5TL1 native |
| PLM (Plain) | rvbase 8db8f9cda | the Plain kernel (trapk/plain), stock OpenSBI with FW_FAST_RDTIME, caplifive-plain.dtb | the Plain-matched native (d11c11ae…, MANIFEST.json) |

Each arm is built exactly as its test-input campaign was (b5b2-campaign build-campaign.sh; b5b2-plain-campaign
make-payload-plain.sh); only the overlay's one stage changes.

## The stage and the overlays (build-gtr.py)

- **The stage** is the campaign's own Line B test stage (c4/b5b2spec/board-stages/B5TL1/502.gcc_r) with only the input
  changed: in/ holds SPEC's train `control` and `train01.c` (sha256 equal to the SPEC tree's data/train/input), run.sh
  has `t1.` → `train01.` and `test` → `train` in its three stage lines (checked reversible: no other byte differs),
  plan.json is P1's train01 plan (size train, the same argv). Not P1's train run.sh, which carries the P1 module's
  sysfs settings and a /proc snapshot inside the timed window.
- **The overlays** are the campaign's g1b overlay (its init reads /stages.order and /stages.bound) with its stages
  replaced by this one stage, bound **10,800 s**; PLM's also takes the Plain campaign's one control change (smoke.dom →
  plain-smoke). Every other file is asserted byte-identical to the campaign overlay.
- The command: `cpugcc_r_base.native train01.c -O3 -finline-limit=50000 -o train01.opts-O3_-finline-limit_50000.s`.
  Its .s output (about 1 MB) is above the in-band limit, so the board carries its sha256; the reader passes it only if
  that hash equals SPEC's reference file byte for byte (run-stage.py's exact-match rule), else specdiff cannot run and
  the stage reads MISS.

## The twin replay (before any boot)

CF on qemu-crv (trap route), CS on qemu-on.sh (spatial only), each with fw-y at 962M (camp-twin's recipe); PLM on the
Plain twin (twin-plain.py's recipe: `-cpu rv64,sstc=false`, fw-n). **Required:** the stage reaches QSTEP-END rc=0 on
each, the .s hash equals SPEC's reference on each, and every output hash is equal across the three arms. Read into
an amendment before any boot. This is also the train item 6 memory check for gcc: the run must fit in 962 MiB.

## The session

- **Board 3**, after the attribution session (b5b2-attrib) ends, b42c8c644 resident: CF, CF, CF; flash 14f2ef81a: CS,
  CS, CS; flash rvbase 8db8f9cda: PLM, PLM, PLM; flash back to b42c8c644. N = 3 per arm, nine boots. rvbase ran on
  board 3 for P1's Plain rows; it never ran Line B's Plain kernel there, so the first PLM boot is its Tier 1 and size
  proof on board 3 (a VOID is re-run once, then the session stops after the flash back).
- The boot gate is the board lane's fixed one: READ only with RUN END rc=0, `TRAPTEST: done seen` and the grade's
  done=yes. CF and CS graded with grade-spec-chain-v2.py, PLM with grade-spec-chain-v2-plain.py, SPEC_STAGE_ROOT =
  gtr/stage-root. A board 1 alternative needs an amendment (ISSUES I-18).
- Each boot's time is `@@SPEC-END up1 − up0`.

## Predictions (written before the twin replay and any boot)

- **G1.** Every boot passes, and the .s equals SPEC's train01 reference byte for byte on all three arms.
- **G2.** CF/PLM reads above 1. No band: P1's figure is 1.2015 (paper, Fig. 8) on another core and Plain kernel, and
  Line B's other stages moved from P1 by −1.6 % to +7.1 % on Full and −4 % to −8 % on Plain.
- **G3.** CF/CS within ±2 %. P1's Full over +Spatial on train01 was 1.0109.
- **Repeat spread** per arm below 0.5 % (the campaign's per-board spread on long stages is at most 0.06 %).
- No band stops a run.

## Disclosures

- train01 is one of SPEC's three gcc train inputs; a reportable SPEC train run uses all three (200.c, scilab.c,
  train01.c). This kit measures train01 only, as the paper did.
- The board and arm order are blocks, not ABBA: three flashes instead of five, accepted because Line B's same-board
  repeat spread is 0.06 % or less on long stages; the boards' offset is about 0.06 % on CF.

## Amendment 1 (runtime lane, 2026-12-01): the twin replay read; before any boot

**Result: G1 holds on the twin.** Each arm's stage reaches QSTEP-END rc=0 with `control … rc=7`, graded PASS
(`specdiff 1/1 PASS`); the .s equals SPEC's train01 reference byte for byte (c786c07f51d56232…) on all three; all five
output hashes are equal across CF, CS and PLM.

| arm | twin | boot log (not committed) | grade | twin time (not a prediction of the board's) |
|---|---|---|---|---|
| CF | qemu-crv, fw-y, 962M | trapk/run-gtr-CF/boot.log | B5TL1-502.gcc_r=PASS | 221.15 s |
| CS | qemu-on.sh, fw-y, 962M | trapk/run-gtr-CS/boot.log | B5TL1-502.gcc_r=PASS | 191.97 s |
| PLM | twin-plain.py, fw-n, 962M | gtr/twin/PLM-gtr/boot.log | PLM-502.gcc_r=PASS | 69.05 s |

- **Correction to "The stage and the overlays":** the .s is NOT carried by its hash alone. The campaign init exports
  `SPEC_INBAND_MAX=67108864` (init:8), so the 992,757 B .s ships in-band and specdiff runs on it, as for every other
  output. The board's UART carries it gzip'ed and base64'ed (about 100 KB).
- **Positive controls:** a copy of CF's log with one instruction in the in-band .s changed (`mov` → `mox`) grades
  `specdiff 0/1 PASS`, MISS, exit 1. A copy with only the .s hash line changed still grades PASS: the grader validates
  the in-band file and does not cross-check it against its hash line. The cross-arm hash compare above uses the hash
  lines; the specdiff uses the files.
- The memory check (train item 6) for gcc: the run completes at 962M on all three twins.
- Nothing else changes. The board lane arms the session on board 3 after the attribution session's .done.

## Amendment 2 (runtime lane, 2026-12-01): the C10 rule, which this file omitted; before any boot

This file did not state how preflight's C10 is applied, and the payloads are above its 20 MB working budget: CF and CS
21,662,216 B, PLM 21,661,704 B. The board lane's orchestrator (orch-gtr.sh, sha16 dad0dfe8bf223918) already applies
the Plain campaign's rule and cites it as this file's. It is written here before any boot. Nothing else changes.

- **C10:** a payload above 20 MB proceeds only if preflight's ONLY block is C10's 20 MB working budget. The boot's
  log line cites a boot of the same size on that seal. Any other block stops the session. There is no DECLARED bake.
- **The size proofs**, read in the orchestrators' logs:
  - CF, 21,662,216 B on b42c8c644: camp2cb1-b2-20261126T1809 02 CF-B5TL1-g3 (board 2), RUN END rc=0, done seen; also
    camp8-b3-20261126T2207's CF-B5TL1-x264b rows on board 3.
  - CS, 21,662,216 B on 14f2ef81a: camp2-b1-20261126T1544 03 CS-B5TL1-g3 (board 1), RUN END rc=0, done seen.
  - PLM, 21,661,704 B on 8db8f9cda: plm4-b2-20261130T0704 02 PLM-x264b (board 2), READ. On board 3 the first PLM
    boot is still its Tier 1 and size proof, as "The session" says.
- **Not a gate here:** dev's DECLARED mode (fw-declared-payload.py at 8e31ba987891 reads every concatenated archive). It
  passed the Table 3 payloads, but this session is armed on preflight 6daffca3824c with the size rule, and it is not
  changed while it waits.
