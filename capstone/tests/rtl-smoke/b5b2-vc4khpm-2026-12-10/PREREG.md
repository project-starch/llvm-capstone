# vc4khpm: the HPM mechanism check behind vc4kab's mcf reading (runtime lane, 2026-12-10)

*Written and pushed before any boot. Requested by rtl as the mechanism check for vc4kab (PREREG 6aae4a2e9f49). It gates
nothing.*

## What

- **One HPM mcf boot on each seal, on board 1, under (c):**
  - nb-full 8b8bb0ae8;
  - nb-full-vc4k e4040462f.
- **Image:** HPMcF-mcf.
  - Firmware: sstchpm's HPM firmware sbi-hpmF2 (events 1, 2, 23, 29, 30, 31).
  - DTB: `_sstc`.
  - Overlay: sstchpm's ovl-F-mcf.
- **It equals HPMbF-mcf except for the DTB:** overlay.cpio and initramfs.cpio are identical.

| image | sha256 | bytes |
|---|---|---|
| HPMcF-mcf | b7ee520c0a443a130ee7890c1e0c294bba98f77a78b1885e270bc3a1adb6a0e9 | 17467912 |

- **hpm-stage.py sha16 de036f63b29c75da** (sstchpm's).
- **Orchestrator:** `orch-vc4khpm.sh`, derived from orch-sstchpm.sh.
  - Seals A then B, one boot each, then the flash back to b42c8c644.
  - Graded by grader v2 b976d2884c8c42d5.
- **When:** on board 1 after its vc4kab session, before its kf2 session.

## Predictions (rtl's, land/rtl-vc4k; written before any boot)

- **ev23 (verdict-cache miss), vc4k / nb-full:** about 55 M / 180 M = 0.31, band [0.20, 0.45].
  - Inside the band with a short mcf time gain in vc4kab means cycles per miss are short.
  - Above the band means flushes.
- **ev29 (record-TLB walk started), vc4k / nb-full:** 0.72, band [0.55, 0.90] (Amendment 3, f248db47e3ca).
- **nb-full's ev23 under (c):** within ±1 % of sstchpm's 180,444,365, the same seal, board and firmware.

## Dry run

dry-b1.orch.txt: a stubbed run on sstchpm's recorded HPMbF-mcf console. Both seals flashed and read back, both boots READ with HPM rc 0, and the session ended with the fallback resident.
