# The Line B corpus on the board: the six boot kits (nested lane, 2026-12-01)

Each boot CB1-CB6 is one twin-read overlay (`ovl-lb1`, `ovl-lb2`, `ovl-pgmm`, `ovl-lb3`, `ovl-lb4s`, `ovl-lb5c`)
changed only by `make-board-kit.py SRC DST SPEC` (the nested-corpus boot's tool, here as it ran):
- /init becomes trapk/fpga/init-ordered-bound, with the per-stage bounds of `cb<N>.spec`;
- each per-run watchdog is raised as the spec's `timeout OLD NEW` lines say, every replacement counted;
- `@@UP <uptime>` follows each run's end line, outside every reader's run text.
The payloads are runtime's `trapk/fpga/make-payload.sh` (KEEP=y, DTB caplifive-b5b2-wide.dtb). `SHA256.txt` holds
their hashes and the predictions'. The lane doc's corpus board pre-registration gives the bounds' rule, the grader
(`../grade-lineb.py`) and the readings to expect. `cb*.spec` v1 (minimum 600 s, no headroom watchdog) was replaced
before any payload was handed over, so that a board-only hang cannot cut a stage before its own watchdog fires.

**2026-12-15: the same six kits on vc4k e4040462f.** The six boots are re-registered unchanged on the Optimized
bitstream: the same payloads, predictions, grader and bounds, re-checked by hash. Only the bitstream changes; the
corpus keeps its own footing (the fpga kernel, timer (b), wide grants). The pre-registration is in the lane doc,
"The Line B corpus on vc4k".
