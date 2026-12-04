# Line B's codegen half on gcc train01 and perl's test.pl, with the F1 census: results (2026-12-03)

Pre-registration: PREREG-trainft.md, 6d2ec9f14e84, with Amendment 1 (36f52e3910f3; the driver bound 9041c91eeb6e),
each pushed before the boot.

**Line B Full executes what P1 Full executed on the paper's own gcc and perlbench inputs too.**
- B5TL1 against FRCDKMSa3: gcc train01 +0.055 %, test.pl −0.028 %, makerand −0.004 %.
- Plain-matched against RVAL: −0.024 %, −0.132 % and −0.000 %.
- Line B's Full/Plain instruction ratios equal P1's to three digits: gcc train01 1.1275 against 1.1266, test.pl
  1.1205 against 1.1193, makerand 1.1221 against 1.1221.
- So Line B's time above P1's on these stages is time per instruction, as on x264 (RESULTS.md), and not extra
  instructions. Every prediction holds.

## The boot

- Driver: lbcount2/drive.py on nested's CF loader kernel (pay-kcf-1/Image, 743df74020843af0), qemu-crv, fw-y, -m 962M,
  capmix3 at shift 1. The initramfs is 8e6ecd8cb3e87a1e.
- It waited 1,851 s for the QEMU lock and ran 3,640 s. QEMU exited on the guest's poweroff.
- All seven stages rc 0; no watchdog line.

## Predictions graded

1. **Reader control: HOLDS.** 538.imagick_r-b5 reads 94,486,313 image instructions, against 94,485,868 ± 3,000 (+445).
   It runs on the CF loader kernel at shift 1, where the first count boot ran on the trap kernel at shift 4.
2. **Outputs: HOLDS.**
   - gcc's .s is c786c07f51d56232 on both arms;
   - makerand.out is 539d02dc10fabf70 on both;
   - test.out is d9e88cdc9c12ac02 on B5 and b41ee90a9ea04241 (SPEC's) on PLM;
   - every stage rc 0, with no cut.
3. **gcc train01: HOLDS.**
   - B5TL1: 12,228,679,415 user, against FRCDKMSa3's 12,221,915,181: +0.055 % (band ±1 %);
   - Plain-matched: 10,846,099,020, against RVAL's 10,848,722,429: −0.024 % (band ±0.2 %).
4. **test.pl, read whole-user: HOLDS.**
   - B5TL1: 84,456,530,168, against 84,480,153,914: −0.028 % (band ±2 %);
   - Plain-matched: 75,376,257,759, against 75,476,181,526: −0.132 % (band ±1 %).
   - PATH and the leaky-magic.t fault leave both inside their bands.

makerand, for completeness: B5TL1 3,094,692,252 user, against 3,094,824,166 (−0.004 %); PLM 2,758,067,387, against
2,758,076,302.

## The F1 census (Amendment 1)

f1count.py (c714232e5ea1e003) passed its checks: every B5 command's per-PC image sum equals lbcount2's image count
exactly (gcc 12,228,587,966; mcf 26,644,261,994; nab 7,154,811,027; makerand 3,094,629,738). Its ldc count on mcf,
3,806,755,593, equals the capmix capload class of RESULTS.md.

Executed counts. A FLU op is scc, cincoffset(imm), shrink, shrinkto, movc, lcc, seal, init or cderive. The shapes:
- (a): rd ≠ rs1, and rs1 is read within the next 4 instructions before a write or branch;
- (b): the previous instruction is a FLU op on the same rs1;
- (b4): the previous FLU op within 4 instructions, with no branch between, has the same rs1.

| command | image | FLU | (a) | (b) | (b4) | ldc | stc |
|---|---:|---:|---:|---:|---:|---:|---:|
| gcc train01 | 12,228,587,966 | 1,766,379,172 | 183,119,844 | 66,103,468 | 108,919,272 | 1,716,632,415 | 1,206,991,969 |
| mcf | 26,644,261,994 | 3,356,990,139 | 203,116,082 | 217,884,658 | 233,422,853 | 3,806,755,593 | 765,280,966 |
| nab | 7,154,811,027 | 600,107,346 | 126,397,611 | 44,522,533 | 112,089,806 | 308,099,043 | 26,428,628 |
| perl makerand | 3,094,629,738 | 484,549,658 | 114,317,191 | 36,124,515 | 82,549,698 | 498,536,140 | 294,959,749 |
| perl test.pl (leaves) | 81,215,493,802 | 11,757,881,093 | 1,471,097,872 | 301,203,034 | 712,263,662 | 7,612,366,410 | 5,164,165,711 |

**Shares.** (a) is 1.50 % of gcc's image instructions, mcf 0.76 %, nab 1.77 %, makerand 3.69 % and test.pl 1.81 %.
Dynamically that is 10.4 %, 6.1 %, 21.1 %, 23.6 % and 12.5 % of the FLU ops executed.

**The F1 ceiling.**
- **The method:** each (a) event costs +1.63 cycles (a FLU reader) to +2.25 (a load reader) on resident data
  (b5b2-optab, ea481e179d53).
- **The board's cycles** are time × 25 MHz. Line B's core clock is confirmed at 25 MHz on silicon by the runtime lane:
  mcycle advances 24.89-24.90 M per uptime-second in the HPM probe boots on eb0eed044 (b5b2-sstc-full Amendments 4-8).
- **What F1's removal could take off Full's time:**

  | command | share of Full's time |
  |---|---|
  | perl makerand (278.29 s) | 2.7-3.7 % |
  | nab (727.55 s) | 1.1-1.6 % |
  | test.pl (13,395.59 s) | 0.7-1.0 % |
  | gcc train01 (1,926.82 s) | 0.6-0.9 % |
  | mcf (6,367.27 s, the campaign CF mean, b5b2-campaign RESULTS) | 0.21-0.29 % |
- The ceiling counts each (a) event once and no other stall. It is resident-only.
- rtl's F1-A fix removes the claim for a NONLIN rs1 (b5b2-auipcgp arm (d): scc = addi). This census does not read rs1's
  type.
- **The rtl lane (2026-12-03): on Line B silicon every (a) event's rs1 is NONLIN, by construction.** So the ceiling
  above applies as computed, at resident cost.
  - Every capability that reaches a register comes through a load, which decodes NONLIN (fmt_unpack_lane, applied
    to load results at ex_stage.sv:1070-1074 at b42c8c644; that it yields NONLIN is the rtl lane's reading), or is an
    FLU/DYN result derived from those.
  - The two LINEAR producers are illegal on any synthesised Line B build:
    - CAPTYPE: the custom-3 debug family is illegal under CAPSTONE_SUBLET_FMT unless the simulation-only
      CAPSTONE_SIM_DEBUG_MINT is set (decoder.sv:1227-1233 at b42c8c644, read here);
    - CAPENTER traps (the rtl lane's reading, not re-read here).
  - SEALED blocks only MOVC's no-claim, and the (a) shape is FLU ops reading rs1.

## What this does not show

- Time on the board.
- Kernel cost: the counts are user instructions; kernel counts are twin bounds.
- Cache behaviour: capmix3 has no memory callbacks.
- Whether the F1 ceiling is reached on silicon: optab is resident simulation.
