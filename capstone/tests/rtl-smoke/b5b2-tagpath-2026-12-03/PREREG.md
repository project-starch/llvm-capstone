# b5b2-tagpath-2026-12-03: the tag path's cost per SPEC stage on Line B's final seals (PREREG)

Runtime lane, 2026-12-03. Written before any boot of these images and before their twin read. This is the rtl lane's
measurement M1 from its lever inventory, with that lane's sharpenings.

## Why

The lead asked what could shrink Capstone's gap to plain RISC-V. Line B's Full/Plain is 1.193 over the paper's eight
stages, and the gap is spatial:
- +Spatial/Plain is 1.175, and Full/+Spatial is 1.008 over seven stages;
- on perl's full test, about 32 of 37 points lie between +Spatial and Plain (nested lane).

On P1's config B, gcc spent 29.4 % of its run cycles in tag phases, store side, with 1.29 G tag writes (spec-silicon
train PREREG Addendum 115). gcc is also Line B's largest regression against P1 (1.393 against about 1.20). Line B's tag
path (TWC reach 2^14, merge, page bitmap, targeted fill) has never been read on gcc. The only RTL lever the rtl lane sees
moving a 1.39 materially is lever 1: coalescing tag-word writes in the adapter, never tried. This kit decides whether it
is worth building.

## Images (b42c8c644 = TAGF, 14f2ef81a = TAGS)

The campaign's own overlays (SP-B5TL1-<g>/ovl for g4mk, g2i, g1b; gtr/ovl/CF for gcc train01), with /init rewritten by
mkinit.py (in this kit) and /hpmread (b5b2-sstc-full's hpmread.c) added:
- a 280 s sleep bracketed as background;
- every stage bracketed (`stage0-<n>` / `stage1-<n>`, rc kept);
- `TRAPTEST: @@HPM hb-<uptime>` in the 120 s heartbeat, so a stage splits into stage-internal windows and grade v2 strips
  those lines inside in-band blocks.

Kernels are the campaign's (fpga-final, fpga-final-spatial).
- **Firmware.** A clone of sbi-keep 25b14da6 plus b5b2-sstc-full's sbi-hpm-apply.py with events 24, 25, 26, 6, 28, 2:
  tag read issued, marked-page load freed by the TWC, tag write issued, store accesses, cycles in a tag phase, L1D miss.
  Both seals carry 24-28 (perf_counters.sv:142-146 at b42c8c644 and at 14f2ef81a).
- **Build.** FW_FAST_RDTIME=y, by build-tagpath-T.sh.

| image | sha256 | bytes |
|---|---|---|
| TAGF-g4mk | dc7da2b8b5426356f2301d51299d59aa7ed3ce5bc52ab9d5d9d0834b498eaf33 | 19565064 |
| TAGS-g4mk | 184d7e9759bb7ea8003f9c2bc6e1027d633b622b07417cd836d9c9cba648afe1 | 19565064 |
| TAGF-g2i | aaa3a0f138c97a26cbfdf253541134b925bcde469e9bbbbff6938462682e0466 | 17467912 |
| TAGS-g2i | 9854472c15160c25af569e6071d4727954feecc1a5751479e8328f0d02e205ea | 17467912 |
| TAGF-gtr | 007335049c020848407c1b000043a2e9ac81816ba6d1060039270089c960d1df | 21662216 |
| TAGS-gtr | abe9f17eaf09ef940ce738e9657719fe53b5bf2608f9c3a864f96ccaa5db9f46 | 21662216 |
| TAGF-g1b | 5214f1b3777b575e2d06aa1ba8c1048b6b9e402546e33ba8e75e0bf192bb21b7 | 19565064 |
| TAGS-g1b | 9c343e5af14e7c07083c23014e416a79f6a65c2958985b6d40e08de7e4ce7e54 | 19565064 |

## Twin (before any boot)

TAGF-g4mk and TAGF-g2i run on qemu-crv, and TAGS-g2i on the spatial-only QEMU, by camp-twin's recipe with the clone's
generic firmware. Required:
- QSTEP-END rc=0 and grade v2 PASS;
- the `HPMFW ev=24,25,26,6,28,2 … trap=0` line;
- the named snapshots present.

This is read into Amendment 1.

## Sessions (proposed, after the campaign's last rows; fillers yield)

- **TAGF on a b42c8c644 board,** order g4mk, g2i, gtr, g1b. No flash, or a flash read back.
- **TAGS on a board flashed to 14f2ef81a,** the same order, then the flash back.
- **Gates.** As b5b2-sstc-full pass C:
  - the firmware line with trap=0, (inh & 0x1f8) == 0 and (scen & 0x1f8) == 0x1f8;
  - every stage's two bracket snapshots and the sleep pair present;
  - the campaign read gate and grade v2 on each stage's own root.

## Reading (tag-read.py, in this kit)

Per stage, the bracket deltas and the summed stage-internal windows: IPC, each event per k instructions, ev28 as a share
of cycles, and ev26/ev6 (the unfreed fraction of stores).
- **Cost fit.** For gcc train, least squares of window cycles on instret, ev26 and ev2 across its stage-internal windows.
  The fit is correlational, and is labelled so.
- **Lever 1's ceiling** per stage is ev26 × the fitted cycles per tag write × 7/8. The 7/8 is the rtl lane's estimate
  for coalescing 8 granules per tag word on sequential stores.

## Predictions (before any reading; rtl lane's, EST)

- **H-freed.** Line B frees most of gcc's repeat stores. gcc ev26 is 0.15-0.6 G (P1 config B: 1.292 G), and ev28/cycles is
  3-12 % (P1: 29.4 %).
- **H-blind.** Blind tag writes on TWC misses dominate: gcc ev26 ≥ 1.0 G, and ev28/cycles ≥ 20 %.
- **mcf near P1's F config.** ev24 about 0.8 G, ev26 about 0.2 G, ev28 2-2.5 % of cycles (Addendum 115: F 805.6 M /
  239.2 M / 3.61 G of 159.6 G).

## Controls

- **Negative.** The sleep reads ev24-28 ≈ 0, with no capability process running.
- **Consistency.** CS ≈ CF within ±5 % on ev24-26 per stage, because tags are spatial. A large CF-only excess would be a
  lifetime-path effect.
- **Positive.** mcf's ev24 > 0.

## Decision rule (no band on the readings)

- **Lever 1 alive** if its ceiling is ≥ 3 % of gcc's stage cycles.
- **Dead for SPEC** if < 1 % on every stage.
- **Between:** reported, no build.
- **If the fit has no power** (windows too alike), lever 1's test is a directed simulation, not the board.
- **Read-side cost:** a large ev24 with a small ev26 points at a different lever (tag prefetch), never tried.
- **ev28 is never decisive alone.** It measures the adapter's occupancy, not core stall (wt_axi_adapter.sv:500-517).

## Does not establish

- The core factor's mechanism (M2), or the Plain arm. This kit runs Capstone arms only.
- That a cycles-per-tag-write fit is causal.

## Amendment 1 (runtime lane, 2026-12-03): the twin read; before any boot

TAGF-g4mk and TAGF-g2i ran on qemu-crv, and TAGS-g2i on the spatial-only QEMU, by camp-twin's recipe with the sbi-hpmT
clone's generic firmware. Each:
- grades PASS (`B5B2-SPECCHAIN C=ok … =PASS done=yes`; g4mk on g4mkroot, g2i on the board-stages root);
- prints `HPMFW ev=24,25,26,6,28,2 inh=0xfffffe00 scen=0x1ff trap=0`;
- carries the 4 named snapshots (sleep0, sleep1, stage0-, stage1-) and 2 `TRAPTEST: @@HPM hb-` lines (QEMU's run is
  short).

The heartbeat prefix keeps grade v2 reading a SPEC-HASH block with a heartbeat inside it (b5b2-sstc-full Amendment 8,
checked on silicon pass C's capture).

**Read gate (board lane's orch-tag.sh):**
- the firmware line with trap=0 and the inh/scen bits;
- exactly 4 named snapshots for g4mk, g2i and gtr, and 10 for g1b;
- heartbeat lines counted and logged, with no minimum;
- then the campaign read gate and grade v2 per stage's own root.
