#!/usr/bin/env python3
"""count-window-ticks.py CAPTURE (nested lane, 2026-12-27): for every @@SPEC-END line, the TRAPTEST tick lines whose
uptime lies in [up0, up1]. Each tick is one pass of /init's user-mode loop (sleep 120; echo "TRAPTEST: tick $(cut ...)"),
whose U-mode instructions the tick reader counts as program instructions of the command window it falls in.
Exit 2 if the capture has no tick line or no @@SPEC-END line."""
import re, sys
raw = open(sys.argv[1], 'rb').read().decode(errors='replace').replace('\r', '')
ticks = [float(x) for x in re.findall(r'TRAPTEST: tick ([0-9.]+)', raw)]
ends = list(re.finditer(r'@@SPEC-END (\d+) run \S+ \d+ rc=\d+ up0=([0-9.]+) up1=([0-9.]+)', raw))
if not ticks or not ends:
    print(f'ERROR ticks {len(ticks)} SPEC-END lines {len(ends)}'); sys.exit(2)
for m in ends:
    u0, u1 = float(m.group(2)), float(m.group(3)); inw = [t for t in ticks if u0 <= t <= u1]
    print(f'cmd {m.group(1)} up0 {u0:.2f} up1 {u1:.2f} run {u1 - u0:.1f} ticks-in-window {len(inw)} {[round(t, 1) for t in inw][:4]}')
