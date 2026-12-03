# libc's build flags (-capstone-direct-calls, -fjump-tables) on the twin: results (2026-12-03)

Pre-registration: PREREG.md, 967d0ba47ae0, pushed before the boot.

**By the pre-registered rule, the variant is NOT adopted.**
- It removes instructions on every stage, adds none, and every output is equal.
- But on the rule's stages it reaches at most 0.146 % (gcc train01), under the 0.2 % bar. makerand moves 0.0003 %.
- The rule did not name test.pl: perl's full-test harness window, read whole-user, moves −0.346 %. That is reported
  below, outside the rule. It is the one place where libc's calls and switches matter.

## The boot

- lbcount's command: qemu-crv, trapk-749fed26, fw-y, -m 963M, capmix3 at shift 4. The initramfs is 063c673bd9697030.
- It waited 3,794 s for the QEMU lock and ran 7,148 s. QEMU exited on the guest's poweroff.
- Every stage rc 0; no cut.

**The reader, libcount.py, was repaired after the boot and before any reading.**
- Its pre-registered hash was 8eb789799594a444. Its header was malformed: building it from lbcount2.py dropped the
  shebang's first three characters, so a second docstring swallowed the first, and Python refused the file.
- The repair restores the shebang and turns the added line into a comment (a0eef542e1575dc2).
- Its code is lbcount2.py's plus the pre-registered arm-prefix ELF lookup. The diff against lbcount2.py is exactly
  that lookup and the header comment.

## Predictions graded

1. **Reader control: HOLDS.** B5TL1-538.imagick_r reads 94,485,962 image instructions, against 94,485,868 ± 3,000
   (+94).
2. **Outputs equal between the arms: HOLDS.**
   - gcc's .s is c786c07f51d56232 on both arms;
   - makerand.out is 539d02dc10fabf70;
   - test.out is 9d69bc61ad526a1e on both. This is the campaign's perl stage on the trap kernel, without the pselect
     loader, so it is not the full test's d9e88cdc. It is the same on both arms;
   - imagick's test_output.tga is 3f70992184b213de;
   - every hash set has its pre-registered count.
3. **No stage gains: HOLDS. The removal: gcc held, perlbench MISSED low, the rest held.**

| stage | B5TL1 | B5TL1LC | delta |
|---|---:|---:|---:|
| gcc train01 (image) | 12,228,588,014 | 12,210,730,521 | −17,857,493 (−0.146 %) |
| perlbench makerand (image) | 3,094,620,533 | 3,094,609,729 | −10,804 (−0.0003 %) |
| perl test.pl, harness window (whole-user; not in the rule) | 84,390,484,158 | 84,098,544,439 | −291,939,719 (−0.346 %) |
| mcf (image) | 26,644,261,994 | 26,635,899,629 | −8,362,365 (−0.031 %) |
| nab (image) | 7,154,811,027 | 7,153,158,568 | −1,652,459 (−0.023 %) |
| imagick (image) | 94,485,962 | 94,344,478 | −141,484 (−0.150 %) |
| lbm (image) | 6,092,401,820 | 6,092,397,755 | −4,065 |
| xz, 12 commands (image) | 49,619,823,268 | 49,619,790,678 | −32,590 |

- **Against the predicted bands:**
  - gcc −0.146 % lies in 0.1-1 %: held.
  - perlbench makerand −0.0003 % lies below 0.1-2 %: missed low. makerand's time is in its own code, not libc's.
  - Every other stage is at most 0.5 %: held.

## The rule

The rule adopts the variant only if it removes at least 0.2 % on any of perlbench, gcc, xz or mcf:
- perlbench (makerand, the rule's stage) 0.0003 %;
- gcc 0.146 %;
- xz 0.0001 %;
- mcf 0.031 %.

None reaches 0.2 %. **NOT ADOPTED.**

**Outside the rule:** perl's test.pl window moves −0.346 % (about 292 M instructions), most of it presumably libc's
own calls and switch dispatch under perl's process-per-script harness. That is not measured here.
- If the paper's perlbench row is the full test, that is the one stage where this lever is above the noise of an
  instruction count.
- A re-registration naming test.pl would be needed to adopt it on that ground.

## What this does not show

- Time.
- The runtime's and builtins' flags, which are unchanged.
- x264, which is not in the boot.
