# The own-allocator ports on the Optimized footing (nested lane, 2026-12-11)

The runtime lane requested these images for the paper's "Optimized (Dec 11)" configuration (VC4K-C: Full on vc4k
e4040462f, timer (c), LPF natives). They put the two SPEC ports that `\evalSpecOverheadBound` covers onto that footing.
Each port runs as a stock/protected pair with everything else equal:
- perl, sv-heads: nested-workloads cbd14ff6b5c4, +5.28 % on P1;
- gcc, alloc-pool: 86a4e1d6be04, +5.09 % on P1.

Paths read `<hdd>/` for the lab disk. Hashes of what ran: `RAN-SHA256.txt`.

## Natives (`build-natives.sh`, output `build-natives.out`, census `scan.txt`)

Each arm starts from the compiler lane's LPF build tree (`<hdd>/capstone/perf/cclever/arms/LPF/spec/<bench>`, read-only):
- the tree is copied and every `.o` deleted;
- it is recompiled with its own `compile.txt` and `link.txt`;
- the image is stripped as `build-arm.sh` strips it.

So the compiler and every option are LPF's: `LPF/sdk/capstone-cc` running llvm-parity clang 97733274761e with the lp64d
SDK, plus `-capstone-no-pre-lla -capstone-cap-addr-trunc-free`. Compiler and script hashes are in `inputs.txt`.

| arm | what differs | strip.dom | CDERIVE | CREVOKE | CRENEW |
|---|---|---|---:|---:|---:|
| perl-stock | nothing: the replay control | `ba409ffa4881319e` = LPF's | 6 | 5 | 1 |
| perl-heads | `port-sv-heads.py`, `fix-lookup.py`, `fix-lookup-pages.py`; `-DPERL_CAPSTONE_SUBLET -include oneop-shim.h -I<inc>` on all 69 lines | `2aeb893af5a2b2b4` | 10 | 6 | 1 |
| gcc-stock | nothing: the replay control | `f4177e47e7f5dfbe` = LPF's | 6 | 5 | 1 |
| gcc-fix | `fix-stale.py` and `port-alloc-pool.py`, no define (P1's stock arm) | `6712d2bce212a63b` | 6 | 5 | 1 |
| gcc-pool | gcc-fix plus `-DGCC_CAPSTONE_POOL -include oneop-shim.h -I<inc>` on alloc-pool.c's line (P1's protected arm) | `13015cd6834c35e2` | 8 | 6 | 1 |

- **Both replay controls reproduce LPF's images byte for byte.** These are the natives in lpfkit-sc's CF-SC-LPF-gtr and
  CF-SC-LPF-ft.
- **Objects that differ.**
  - gcc-fix differs from gcc-stock in `df-scan.o` only. Its `alloc-pool.o` equals LPF's, because without the define the
    preprocessed source is unchanged.
  - gcc-pool differs from gcc-fix in `alloc-pool.o` only.
  - perl-heads differs from perl-stock in 15 objects. The define and the shim are on every line.
- **Sources and compile lines.**
  - Source diffs against LPF's tree: `perl-heads.sources.diff` (gv.h pad.c pp.c pp_ctl.c pp_hot.c sv.c sv.h) and
    `gcc-fix-and-pool.sources.diff` (alloc-pool.c df-scan.c).
  - gcc-pool's one compile-line change is in `gcc-pool.compile-line.diff`.
  - perl-heads' patched sources equal the P1 port's tree (`perlspec/fx2/prot6`), apart from Makefile.spec. The script
    asserts this.
- **The shim** (`oneop-shim.h`, `335b499c…`) is Fig. 10's one-operand revision, as on the "Full + ports" arm:
  `capstone_cap_revoke_child(parent, child)` becomes `capstone_cap_release(child)`. The frozen runtime headers equal
  the lp64d SDK tree's (`c4/wt-lp64d`).
- **These are the P1 ports, not oneop's later arms.** gcc's is `port-alloc-pool.py` (a CDERIVE per element, a CREVOKE
  at `pool_free`), not oneop's CRENEW "pool" arm.
- **The scanner.** Every ILLEGAL that `scan_illegal.py` (the B5b-2 decoder table) reports is custom-1. LPF's own stock
  images carry the same class, and those images run on vc4k. No other class is ILLEGAL.

## Images

Each image is relinked exactly as lpfkit-sc made its base, with `DTB=trapk/fpga-final/caplifive-b5b2-sstc.dtb`:
- gcc: `trapk/fpga-final/make-payload.sh`, `FW_FAST_RDTIME=y`;
- perl: `vc4kab/make-payload-ft.sh kcf`.

`check-images.py` (output `check-images.out`) repeats lpfkit-sc's checks against each base: `rv64imafdc_sstc` is in the
payload, and the merged initramfs is compared member by member.

| image | stages, in order | fw_payload.bin sha256 | bytes | members differing from base |
|---|---|---|---:|---|
| CF-SC-LPF-gtrfix | B5TL1-502.gcc_r (gcc-fix) | `b287d65391df6d0b6f619a82ecec05f1847578cb51adc15271279b12b756f62f` | 21,662,216 | the native only (base CF-SC-LPF-gtr) |
| CF-SC-LPF-gtrpool | B5TL1-502.gcc_r (gcc-pool) | `f24e6233b6c45f8941feee294032b927fb72cef550d3ea3c88043895d3d4328e` | 21,662,216 | the native only (base CF-SC-LPF-gtr) |
| CF-SC-LPF-ftsv | B5TL1-500.perlbench_r (LPF stock), then B5TL1P-500.perlbench_r (perl-heads) | `e2d8a27ed0080cd42de6529ff90529c539bd9592b517f5d76191d2833f6a06f3` | 23,759,368 | stages.order, stages.bound, and the added stage (base CF-SC-LPF-ft) |

- **gcc stock.** gcc's stock row is lpfkit-sc's existing CF-SC-LPF-gtr (`a91a7248…`). runtime's order is gtr, gtrfix,
  gtrpool, back to back on one board.
  - The pool's cost is gtrpool against gtrfix, the P1 pair.
  - gtrfix against gtr is the fix alone.
- **No one-boot gcc image.** A three-stage gcc image (`make-ovl.py`, ovl-gtr3st) builds to 32,147,976 bytes, over the
  26,000,000-byte kit cap. Each gcc native adds about 10 MB to the initramfs, so even two stages are over the cap. That
  image is kept on `<hdd>` and is not offered. `build-payloads.out` names it by its first name, CF-SC-LPF-gtrpool.
- **perl's added stage** has only its own native and plan.json. Its `in/` and `natperl` are symlinks to the stock
  stage's, because `run.sh` copies `"$S/in/."` and runs `"$S/natperl"`, and both resolve through a link.
- Each stage keeps its stock bound: gcc 10,800 s, perl 21,600 s per stage.
- The kernel is unchanged: CF-SC-LPF-ftsv's vmlinux `.text` and `.head.text` (`c63b0244…`, `410d6f36…`) equal
  CF-SC-LPF-ft's.

## Twin (`twin.sh` for ftsv, `twin2.sh` for gtrfix and gtrpool)

The replay runs as lpfkit's `twin.sh` ran the LPF images:
- `run-trap-q-long.sh` with fw-y and 962M memory;
- the overlay's own /init and the payload's Image;
- the CF auipcgp twin (`c4/agpkit/qemu-agp-cf.sh`), with sstc off as there;
- under qemu.lock.

Grading uses `grade-spec-chain-v2.py` with every stage of the image. For ftsv, `results-ft.py` and `ft-read-gate.py`
also run on each stage.

**Prediction, written before the twins read:**
- Both perl stages read as lpfkit's CF-LPF-ft twin did: MISS, specdiff 1/2 (leaky-magic.t), makerand.out `539d02dc`,
  test.out `d9e88cdc`, FT-READ-GATE PASS.
- Both gcc images PASS.

**Read (2026-12-11, `results-twin.txt`): every prediction held.**
- **gtrfix and gtrpool PASS.** 502.gcc_r train, specdiff 1/1 each.
- **ftsv: both perl stages MISS exactly as LPF's stock twin did.** specdiff 1/2, `makerand.out` `539d02dc` (= SPEC's),
  `test.out` `d9e88cdc`, FT-READ-GATE PASS on each stage. The per-stage output files in the grade dir hash identically
  across the two stages.
- **Each perl stage takes one cause-28 fault, both at pc `0x3ff7c01528`.** That is the pc LPF's stock twin reads.
  - stock: pid 241, ra `0x3ff7c32908`;
  - heads: pid 1242, ra `0x3ff7c32ad0`.
  - The return address moves with the relinked text, and the faulting pc does not.
- **`results-ft.py` reads the whole capture, not one stage.** Its per-stage outputs are the same file, and its fault
  list holds both stages' faults. Per-stage readings come from `grade-spec-chain-v2.py`'s `<stage>/files`, as above.
- The twin's seconds are QEMU times, not a measurement, and no overhead is read from them.

One context line of `perl-heads.sources.diff` is redacted in this copy: perl's upstream `sv.c` cites a mailing-list
message id, which carries an email address. The original diff is in `<hdd>/capstone/nested/lpfports/diffs/`.

## Board (runtime's board 3, vc4k e4040462f, session b3-PT-20261210T1646; nested lane's regrade in `results-board.txt`)

The firmware hash of each boot matches its image. Every reading equals the twin's: the verdict, the per-stage output
hashes, and each perl stage's single fault pc and ra.

| pair | stock s | protected s | protected/stock | protected vs Plain (c), mean of 3 |
|---|---:|---:|---:|---:|
| gcc train01: gtrpool vs gtrfix | 1,709.64 | 1,802.18 | 1.0541 | 1.3515 |
| perl full test: heads vs stock stage (run0+run1) | 11,390.42 | 11,922.04 | 1.0467 | 1.3174 |

- gtrfix against gtr (1,711.67 s) is 0.9988: the df fix alone is neutral.
- The paper's convention is the product of two ratios, Full/Plain (c) × the port ratio: gcc 1.3530, perl 1.3177. It
  prints 35 % / 32 % either way.
- **Limits.**
  - N=1 per protected row.
  - perl's heads stage runs second in the same boot as its stock stage, so stage order is not counterbalanced.
  - Both Capstone perl stages MISS on leaky-magic.t, as LPF stock does, while Plain passes.
