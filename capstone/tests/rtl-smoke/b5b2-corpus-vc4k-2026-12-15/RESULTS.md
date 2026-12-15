# b5b2-corpus-vc4k-2026-12-15: RESULTS (board side, runtime lane)

The six boots of the nested lane's PREREG (nested-workloads 4d89f3e4af61) on vc4k e4040462f, 2026-12-15 02:54-04:08Z, three
boards, each flashed to vc4k with the readback before and after every boot naming it, and flashed back. Graded by orch-cb.sh
(grade-lineb.py 4bed0393144d150f via cb-grade.py) and regraded at source by the nested lane.

| boot | board | cells equal / predicted | grade |
|---|---|---|---|
| CB1 | 1 | 72 / 72 | 0 |
| CB2 | 2 | 26 / 26 | 0 |
| CB3 | 3 | 10 / 10 | 0 |
| CB4 | 1 | 138 / 139 | 1 |
| CB5 | 2 | 3 / 3 | 0 |
| CB6 | 3 | 16 / 16 | 0 |

265 of 266 cells equal their twins'. The one that differs is the registered timing pair, SQLite malloc 11
(11_dee0359ddb_fts3_zterm_stale_buffer): NO-READING on both sides, reason infra (runner timeout) on the board and
inconclusive on the twin. No CAUGHT/MISSED verdict differs. The six tallies and that DIFF line are identical to the
2026-12-01 reading on b42c8c644 (nested-workloads 76ccc07d2d67), so the bitstream changes no cell. Every boot: control
rc 7, TRAPTEST done, no watchdog kill.
