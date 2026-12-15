# b5b2-t3lpf-2026-12-14: Table 3 on the Optimized configuration, RESULTS (runtime lane)

Pre-registration: PREREG.md (d43a7d1a7356) and Amendments 1-8 (4624075497d8, e27b9897517c, 6101261b2f95, b9a496beb76a,
86d293bfbfb5, f05b97642e14, b535d8e78cee, d2b350707734), each pushed before its boot. Every boot on vc4k e4040462f
(readback before and after), timer (c) DTB daf7b7ffffc3afd2; images and twins as registered. Graded at source by this
lane with reader v1 (7f33fa7fbaa8d97f) or, for the two-boot rows, reader v2 (d5a202aed34a9426) joined over both
halves; every board line regraded independently by the nested lane (nested-workloads 53ea4e9e5310,
tests/t3lpf/results-board.txt). Run time only: the Optimized payloads carry no tick-log kernel, so the paper's
"cycles outside the kernel" column is not measured here.

| row | session(s), board | stock s | protected s | change | prediction |
|---|---|---|---|---|---|
| FFmpeg | T3A, 2 | 69.00 | 68.85 | -0.203 % | [-0.5, +1.0] IN |
| FFmpeg (repeat) | T3G, 2 | 69.00 | 68.86 | -0.217 % | IN |
| memcached | T3A, 2 | 227.59 | 229.12 | +0.670 % | [+0.5, +3.5] IN |
| memcached (repeat) | T3G, 2 | 227.69 | 229.12 | +0.630 % | IN |
| SQLite | T3B, 3 | 25.35 | 26.25 | +3.571 % | [+0.5, +4.0] IN |
| SQLite (repeat) | T3G, 2 | 25.35 | 26.25 | +3.551 % | IN |
| mruby | T3B, 3 | 415.39 | 430.45 | +3.624 % | [+2.5, +7.0] IN |
| mruby (repeat) | T3G, 2 | 415.44 | 430.98 | +3.741 % | IN |
| PostgreSQL | T3C, 2 | 507.87 | 547.37 | +7.777 % | [+5.0, +13.0] IN |
| PostgreSQL (repeat) | T3G, 2 | 508.05 | 547.16 | +7.696 % | IN |
| CPython | T3F, 1 (two boots) | 957.09 | 989.80 | +3.418 % | [+2.0, +8.0] IN |
| CPython (repeat) | T3H, 1 (two boots) | 957.28 | 989.74 | +3.391 % | IN |
| PHP | T3D, 3 (two boots) | 2364.84 | 2410.67 | +1.938 % | [+0.5, +4.5] IN |
| PHP (repeat) | T3J, 2 (two boots) | 2366.18 | 2409.93 | +1.849 % | IN |

- Every output equal to its twin's, every rc 0, no fault, control ok, in all 16 boots.
- The two runs of a build differ by at most 0.442 % (PHP stock, T3J, whose u1 and u2 are in different boots: CPython and
  PHP split each reading over two boots); a row's two readings differ by at most 0.117 points (mruby, on two boards).
- Means of the two readings: SQLite +3.56 %, CPython +3.40 %, PostgreSQL +7.74 %, FFmpeg -0.21 %, mruby +3.68 %,
  memcached +0.65 %, PHP +1.89 %. Perl's row is the SPEC port of b5b2-vkc-2026-12-10 (sv-heads against stock,
  perlbench full test, three runs, mean +4.69 %).
- Against the paper's P1 run-time column: PostgreSQL rises from +4.9 % to +7.7 % and SQLite from +1.6 % to +3.6 %;
  memcached falls from +2.4 % to +0.7 %; the others move by at most 0.6 points (Perl 5.3 to 4.7). Not explained here: this kit measures
  run time only, so it cannot say which term moved.
- Cancelled unrun, before any booking or flash: T3E (moved to board 1, Amendment 5) and T3I (moved to board 2,
  Amendment 8).
