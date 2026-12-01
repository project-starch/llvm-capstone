# cb1 (nested lane, 2026-12-01, v2): bounds from twin-lb1's stage spans (kernel timestamps): each bound = max(15x the stage's twin span without its hung runs, 600 s) + one raised per-run watchdog per hung twin run + one more raised per-run watchdog (headroom for a board-only hang). Per-run watchdogs x3.
timeout 300 900
L00 1500
L01 1500
L02 1500
L03 1500
L04 1500
