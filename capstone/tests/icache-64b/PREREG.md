# The I-cache at 64-byte lines on perl's full test: a twin model reading (pre-registration, 2026-12-03)

Written by the compiler lane before either boot. This is the runtime lane's audit item 4: "the twin I$ model at 64 B
on both arms' perl test.pl images".
- **The motivation:** placement-policy step 1's model (RESULTS.md) counts about 2.3 G user I$ misses in test.pl on
  Line B's Full image, at b42c8c644's 16-byte lines.
- **The defect that blocked P1's 64-byte variant** (R-77) is fixed on Line B.
- **The question:** how many of those misses, and how much of the Full arm's excess over Plain, would 64-byte lines
  remove, at the same 32 KiB and 8 ways?

## The instrument

icmark.so (c4/placement/icmark.c, as step 1 used it): an L1 I$ model, 32 KiB, 8 ways, true LRU, indexed by virtual
address.
- Every executed instruction fetches its line, and a straddling one fetches two.
- Accesses and misses are snapshotted at each mark1/mark2, split into user and kernel.
- It loads in qemu-crv at line=64 (header `sets=64`).
- Its unit test and limits are those of placement-policy PREREG.md: no BHT or BTB, no fetch alignment within a line,
  no D$, and LRU where CVA6 replaces pseudo-randomly. Absolute misses are the model's.

## The boots

Two boots, one per line size (16 and 64), the same initramfs (d5f8ff33f8595000), on nested's CF loader kernel
(fulltest/pay-kcf-1/Image, 743df74020843af0), so test.pl runs as on the board.
- The rest of the command is lbcount2's: qemu-crv, fw-y, -m 962M.
- The stages are the perl full test, makerand then test.pl, for B5TL1 (nested's ovl1/cf stage) and Plain-matched
  (ovl1/plm).
- Every command is bracketed by mark1/mark2. Each perl stage's bound is 21,600 s.

| file (c4/ic64) | sha256 (first 16) |
|---|---|
| make.sh | 53eaf8c0ebb9b901 |
| init | f9a5684e7712d592 |
| drive.py (lbcount2's, icmark in place of capmix3; argument = the line size) | d468ccbd00591f56 |

**The reader is icread64.py (17ac9e6ddd8e31c0):** per command and line size, user accesses and misses, SNAP 2k minus 2k−1.
- It also prints the 64/16 miss ratio and the Full − Plain miss excess at each size.
- Missing data or a short SNAP count is an ERROR.
- Control: on a synthetic pair of captures it returns the planted values exactly, and a capture two SNAPs short is an
  ERROR.

## Predictions

1. **At 16 B,** B5TL1's test.pl reads user misses of the order of step 1's 2.3 G, within a factor of 2: the kernel
   differs (kcf, not 749fed26) and so does the boot.
2. **At 64 B, misses fall on every command:** test.pl to at most 0.5× its 16-byte count on both arms. Code is
   sequential within a line.
3. **The Full − Plain excess in test.pl misses** falls by at least as much, in proportion.

## What it decides

- **If (2) holds,** misses × a miss penalty bounds what 64-byte lines could remove. The penalty is not measured here;
  step 1 used 20 cycles as its scale.
- **The bound goes to the rtl lane** as input to a 64-byte-line build decision. On its own it is not a reason to build:
  step 1 showed this model's misses do not track the board's placement times on makerand and nab, where the code fits
  the cache.
- **If (2) fails,** the line size is not a lever for this workload and the item closes.

## What this does not show

Time; any miss penalty; the D-cache; the BHT and BTB.
