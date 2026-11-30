# Census: the pointer size used as a word size, in the 8 SPEC programs and the 8 Table 3 ports (2026-11-30)

**What was searched.** Each construct was searched by name: `sizeof(void *)`, `sizeof(char *)`, `sizeof(unsigned char *)`
(spacing variants), `__SIZEOF_POINTER__`, `SIZEOF_VOID_P`, `SIZEOF_CHAR_P`, `PTRSIZE`, `PTR_SIZE`, `POINTER_SIZE`,
`SIZEOF_PTR`, `WORD_SIZE`, `__WORDSIZE`, `UINTPTR_MAX` and `INTPTR_MAX`.
- **The SPEC trees:** spec/tree-board's eight pristine trees (candidates), then the B5TL1 arm's build directories, which
  hold the sources as built, with the port's src.alt applied.
- **The ports:** capstone/ports/{sqlite,cpython,postgres,ffmpeg,mruby,perl,memcached,php} on dev: their patches,
  config scripts and sources.
- **Positive control: x264's `osdep.h:231 #define WORD_SIZE sizeof(void*)` is found** in both the pristine and the
  as-built tree.
- **Not searched:** the ports' upstream source trees, which live outside the repo. Only the ports' own patches and
  scripts were read.

**Classes:**
- **A:** a word size, an integer or accumulator width, a shift or mask, or a code-path selection;
- **B:** sizing or aligning storage for pointers;
- **C:** unclear.

## SPEC CPU2017, as built for B5TL1

| program | hits (pristine) | class A | notes |
|---|---:|---|---|
| 525.x264_r | 17 | **osdep.h:231 WORD_SIZE = sizeof(void*)** | Used by bs.h:84, 90, 97, 98, 107, 115, 162, 166 (the bit writer: **wrong output**, README.md here). osdep.h:282 endian_fix (32-bit swap of a 64-bit value). **me.c:672** `WORD_SIZE == 8 && sizeof(mvsad_t) == 8` and **rectangle.h:50, :77** `WORD_SIZE == 8` select a 64-bit fast path, so Capstone takes the 32-bit branch there: correct output, different work. The port's src.alt does not touch any of them. |
| 500.perlbench_r | 55 | **hv.c:1998** `#if PTRSIZE == 8` | The port sets PTRSIZE 16 under `__CAPSTONE_PURECAP__` (spec_config.h:215) and adapts pad.h and cv.h. `S_ptr_hash` then takes the 32-bit Jenkins hash in place of Wang's 64-bit hash: a different pointer-hash function from Plain's, output-neutral. pad.c:162 is DEBUGGING-only. perl.c:1529's `~(PTRSIZE-1)` alignment mask, in the argv/environ area that `$0` writes, now aligns to 16. |
| 502.gcc_r | 103 | none found | auto-host.h's `SIZEOF_VOID_P 8` (from SPEC_LP64) is defined and never used in code. ggc-page.c's HOST_BITS_PER_PTR is 64, the address width, which is right. POINTER_SIZE is gcc's model of the compiled target, not the host. libiberty sort.c's `sort_pointers` radix-sorts `sizeof(void*)` bytes, the capability's metadata included, but nothing calls it (C, dead). The rest are pointer arrays (B). |
| 538.imagick_r | 9 | none | memory.c and semaphore.c aligned allocation (B). random.c:383 folds `sizeof(unsigned char*)` = 16 bytes of a pointer, metadata included, into its entropy (C; outputs are equal across arms). |
| 557.xz_r | 4 | none | args.c argv (B). liblzma index.c:451 `4 * sizeof(void *)` is a malloc-overhead estimate in a memory-usage figure (C). |
| 505.mcf_r, 519.lbm_r, 544.nab_r | 0 | none | mcf's src.alt already moves 16-byte pointers whole (srcalt-notes/505.mcf_r.md). |

## The Table 3 ports (their patches and scripts on dev)

| port | hits | reading |
|---|---:|---|
| cpython | 60 | **Audited systematically.** Patch 0001 introduces `_Py_SIZEOF_ADDRESS` for the address width wherever `SIZEOF_VOID_P` (16) meant it; patches 0002, 0003, 0007 and 0008 cover the freed-pointer pattern, the radix tree's address bits, pointer-int conversion and the GC links. |
| perl | 12 | **Audited.** Patches 0002 (padlist poison at PTRSIZE 16), 0003 (stash cache under PTRSIZE > IVSIZE) and 0004 (`PTRV` at PTRSIZE 16). Its README names `PTRSIZE == 16` sites. The SPEC copy's hv.c:1998 (above) is the one not adapted. |
| mruby | 8 | **Audited.** 0001 (embed length bits for 16-byte pointers), 0003 (GC region alignment). |
| postgres | 11 | **Audited.** 0010 (Datum as uintcap, `SIZEOF_DATUM SIZEOF_VOID_P`), 0013 (qsort swap by capability). The build checks `SIZEOF_VOID_P == 16`. |
| php | 18 | **Audited.** 0002 (zend qsort swap by capability). zend-cap-mode.c uses `sizeof(void *)` for a header slot (B). |
| memcached | 9 | **Audited.** 0001 (capability alignment). The rest are slab lists and caches (B). |
| sqlite | 7 | Repro and test code only (B). |
| ffmpeg | 5 | Only the buffer-pool study is on dev (B). The 300-frame decode application port is not on dev, so FFmpeg's own bit reader is not audited here. |

## Which outputs are checked only against the arm under test

- **Every SPEC stage but x264 is checked independently.** The board graders (b5b2-board-graders/grade-spec-chain-v2.py)
  pass a stage on specdiff against SPEC's own reference outputs.
- **x264 is the exception.**
  - Its test stage runs no imagevalidate, so the grader's Amendment 13 passes it on equality to X264_REF.
  - Those keys are taken from the B5TL1 twin itself (twin-sp-b5tl1.json, key B5TL1-525.x264_r), the encoded stream
    included.
  - That is a reference produced by the arm under test, and it is how the malformed stream passed.
- **The Table 3 ports' output checks are not read here.**

## What follows

- **x264:** the bit writer is wrong (README.md), and the me.c and rectangle.h branches are a Capstone-only code path.
  With the candidate patch (WORD_SIZE = sizeof(intptr_t)), all three take the same branch as Plain.
- **perlbench:** hv.c's pointer hash differs from Plain's. It is output-neutral, and its time share is not measured.
- **Not covered:** the ports' upstream trees, and FFmpeg's application port.
