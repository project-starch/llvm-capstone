# b5b2-vc4khpm-2026-12-10: the counters behind vc4k's mcf gain (RESULTS)

Runtime lane, 2026-12-11. PREREG cca7ccbd3d0a. Board 1, timer (c), one HPM mcf boot per seal; both READ, HPM rc 0,
outputs PASS. Counter files: `$CAPSTONE_HDD/vc4kab/run/hpm-b1-20261210T0145-0{1,2}-HPMcF-mcf-{A,B}.hpm.txt`, mcf_r window.

| counter | A = nb-full 8b8bb0ae8 | B = vc4k e4040462f | B/A | band (rtl's) |
|---|---|---|---|---|
| cycles | 152,482,714,482 | 146,806,491,365 | 0.96277 | |
| instret | 28,646,612,130 | 28,597,202,131 | 0.99828 | |
| ev23, verdict-cache miss | 180,448,190 | 49,308,680 | **0.2733** | [0.20, 0.45] IN |
| ev29, record-TLB walk started | 458,423 | 344,584 | **0.7517** | [0.55, 0.90] IN |
| ev30 | 28,350,061 | 21,131,331 | 0.7454 | |
| ev31 | 181,656,808 | 50,516,469 | 0.2781 | |

- **nb-full ev23 under (c)** reads 180,448,190 against sstchpm's 180,444,365: +0.002 %, inside ±1 %. IN.
- **Cycles per removed miss:** 5,676,223,117 / 131,139,510 = **43.3**. That accounts for −3.72 % of the window. The timed
  r is 0.9607 (vc4kab, N = 3); about 0.2 point lies outside the HPM window.
- **Not explained here:** instret −0.17 % and L1D misses −167.5 M (rtl's grading, land/rtl-vc4k 0378a8eaee1c). Both are
  reported, not attributed.

All three pre-registered bands hold. The rtl lane graded the same files by script with the same result.
