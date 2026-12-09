# The virtual profile under lp64d: twin instruction counts against lp64 (results, 2026-12-09)

Pre-registration: PREREG.md, 2df7df0097f2, pushed before any lp64d SPEC image was counted or booted.

**nab_r runs 8.3 % fewer instructions under lp64d, and its Full/Plain ratio falls from 1.140 to 1.045.** gcc_r and
lbm_r are unchanged, as predicted. imagick_r falls by 0.38 %, inside its band (Full/Plain 1.0090 → 1.0052). Every stage's outputs are identical
between the arms. perlbench_r misses its band by 8,273 instructions above the upper edge: lp64d is neutral there, and
the band had assumed the change could only remove instructions.

## The readings

The counts come from mixpc.so (one counter per executed address) in the .dom window [0x3ff0000000, 0x3ff8000000). The
boots are runtime's mixcen census boots, each with the census run's own QEMU, Image, firmware and -cpu. The two arms'
initramfs images differ in the natives' bytes only. That is checked for the control: its rebuilt initramfs holds the
census run's files, and every control total equals the census's, as gcc_r's equals the earlier per-address run.

| stage | B5TL1D1G (lp64) | LP64D (lp64d) | Δ | LP64D / B5TL1D1G | prediction | |
|---|---:|---:|---:|---:|---|---|
| gcc_r | 12,063,036,181 | 12,063,094,407 | +58,226 | 1.000005 | within ±0.05 % | holds |
| nab_r | 7,152,015,259 | 6,557,048,610 | −594,966,649 | 0.91681 | [0.895, 0.935], model 0.913 | holds |
| lbm_r | 6,092,403,165 | 6,092,404,134 | +969 | 1.0000002 | within ±0.05 % | holds |
| imagick_r | 94,476,802 | 94,121,698 | −355,104 | 0.99624 | [0.989, 1.000] | holds |
| perlbench_r | 2,862,672,990 | 2,862,681,263 | +8,273 | 1.0000029 | [0.988, 1.000] | **misses** (+0.0003 % above the edge) |

- **The LP64D natives** were checked by hash in each boot's overlay: gcc 7a118d100a49b69e, nab 820a269bad78e527, lbm
  f35aec513dd56a90, imagick c3094510b4a11586, perlbench 2186c397ab17b50b.
- **Outputs:** on all five stages, outcmp.py reads SAME. That covers every line inside @@SPEC-HASH-BEGIN/END and every
  @@SPEC-FILE dump: gcc 5 hash lines and 3 dumps, nab 5 and 2, lbm 4 and 2, imagick 8 and 4, perlbench 557 and 2.
  Every @@QSTEP-END reads rc=0, and no fault line appears.
  - The comparison can fail: two different stages read DIFFERENT (rc 1), and a log with no hash block reads NO-DATA
    (rc 2).
- **Order:** gcc_r was read first, as registered.

## nab_r

- **Full/Plain:** against Plain's census count (6,275,504,266) the ratio falls from 1.1397 to 1.0449. The model
  predicted about 1.04.
- **What remains, LP64D against Plain:**
  - FP loads and stores through sp: 322,512,600 (control 892,837,345; Plain 340,446,989);
  - FP-integer moves: 51,279,143 (control 118,518,159; Plain 51,280,228).
  So the stack traffic now sits below Plain's and the moves at Plain's level. The +282M that nab still runs over Plain
  is the capability tax the census found outside the float ABI: exp/log table capabilities, adds, moves.
- **Static check:** mme34 is 1,574 instructions in the linked LP64D binary, as the compile check predicted. It uses
  fs0-fs11 (249 instruction references); the shipped binary's mme34 uses none.

## perlbench_r: the miss

The band's upper edge, 1.000, encoded an assumption that lp64d only removes instructions (FP-integer moves and FP
spills around calls). In perlbench it also adds them, and the two cancel. Whole-program mnemonic deltas, LP64D minus
control:

| removed | | added | |
|---|---:|---|---:|
| fmv.d.x | −7,600,912 | fld | +7,606,653 |
| fmv.x.d | −5,700,680 | fsd | +5,706,435 |
| mv | −5,700,481 | fmv.d | +5,700,680 |

The counts fall in multiples of about 1.9M, which points to a few hot paths executed 1.9M and 7.6M times. Which
functions, and why lp64d adds the f-register loads and stores there, is not attributed.

perlbench is the only stage that calls the setjmp family: sigsetjmp 3, longjmp 1, siglongjmp 1. Its outputs are
identical, 557 hash lines.

## What this does not show

- **Board time.** nab's census on the board read CPI 1.000 (runtime lane), so the instruction reduction is expected to
  carry to time; the board run of these images is the runtime lane's, pre-registered separately.
- **x264, mcf, xz.** They were built (LP64D, and x264w in LP64DA) but not counted here.
- **The ports, and the QEMU application gates under lp64d.** These were not run. A port with assembly sources would
  not link under lp64d yet (PREREG, "Does not establish").
- **imagick_r against Plain** needs one correction to the raw window: Plain's window [0x10000, 0x800000) also holds
  imagevalidate_538, which Full runs outside its .dom window. Less its 59,104,614 instructions (the runtime lane's second
  window, nbhpm RESULTS on runtime/b5b2-linux 0883428f17bb), Plain's imagick is 93,633,198, and Full/Plain moves from
  1.0090 to 1.0052. The raw windows alone give 0.62.
