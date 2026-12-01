# cb4 (nested lane, 2026-12-01, v2): bounds from twin-lb3's stage spans (kernel timestamps): each bound = max(15x the stage's twin span without its hung runs, 600 s) + one raised per-run watchdog per hung twin run + one more raised per-run watchdog (headroom for a board-only hang). Per-run watchdogs x3.
# L03 sq-pools 41.5 s x 15 = 623 -> 900, + 900; L04 sq-malloc 343.4 s, case 11 cut at 300 s: 43.4 x 15 = 651 -> 900, + 900 (case 11) + 900
timeout 300 900
L00 1500
L01 1500
L02 1500
L03 1800
L04 2700
