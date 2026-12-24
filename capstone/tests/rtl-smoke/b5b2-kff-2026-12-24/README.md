# b5b2-kff-2026-12-24: the perl full test in both stage orders (runtime lane's sessions for the nested lane's PREREG)

The registration is the nested lane's: nested-workloads `capstone/tests/t3lpf/tick/PREREG-board-pl.md` Amendment 4
(248736acc715), with Amendment 4a (the twins' rows) still to come. Images CF-SC-LPF-kffA (stock first) and -kffB (heads
first). This folder holds only the runtime lane's session script and its dry runs.

- `orch-kff.sh`: `orch-vkc2.sh`'s ftsv path applied to the two images (see its header for the exact differences). It
  refuses to boot unless PREREG-board-pl.md at PR on origin/nested-workloads carries "## Amendment 4a" and one row per
  image with a 16-hex twin column.
- `dry-run-kff.txt`: the stubbed dry runs, with the READ, NO READING and gate-refusal branches.
- **Boards (the runtime lane's choice, as the amendment leaves it):** the amendment's optional swapped pair is run, so
  each order is read on both boards. Board 1 runs kffA then kffB, and board 2 runs kffB then kffA, each after its N = 2
  tick session (PREREG-board.md Amendment 1). Each session flashes vc4k e4040462f with readback and flashes its fallback
  back (board 1 b42c8c644, board 2 14f2ef81a). A VOID in a session's first boot stops that session, as in orch-vkc2.sh.
