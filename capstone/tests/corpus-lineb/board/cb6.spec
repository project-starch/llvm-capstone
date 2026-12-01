# cb6 (nested lane, 2026-12-01, v2): bounds from twin-lb5c's stage spans (kernel timestamps): each bound = max(15x the stage's twin span without its hung runs, 600 s) + one raised per-run watchdog per hung twin run + one more raised per-run watchdog (headroom for a board-only hang). Per-run watchdogs x3.
timeout 120 360
timeout 600 1800
L00 960
L01 960
L02 2400
L03 2400
