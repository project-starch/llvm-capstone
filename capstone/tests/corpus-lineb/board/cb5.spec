# cb5 (nested lane, 2026-12-01, v2): bounds from twin-lb4s's stage spans (kernel timestamps): each bound = max(15x the stage's twin span without its hung runs, 600 s) + one raised per-run watchdog per hung twin run + one more raised per-run watchdog (headroom for a board-only hang). Per-run watchdogs x3.
# L00 abrs-malloc 362.7 s x 15 = 5,441 -> 6,000, + 5,400
timeout 1800 5400
L00 11400
