#!/usr/bin/env python3
"""train-bound.py PAYLOAD_DIR: print the session bound for a train payload = its overlay's one stages.bound value + 1,800 s.
Reads stages.bound out of PAYLOAD_DIR/overlay.cpio (newc), the overlay the payload was built from, so the runner's bound
can never fall below the bound init enforces inside the boot. Exit 1 if the cpio has no stages.bound or it is not one
'<stage> <seconds>' line."""
import sys
d = open(sys.argv[1] + '/overlay.cpio', 'rb').read(); i = 0
while i < len(d):
    h = d[i:i + 110]
    if h[:6] != b'070701': sys.exit('not a newc cpio')
    fs, ns = int(h[54:62], 16), int(h[94:102], 16)
    nm = d[i + 110:i + 110 + ns - 1].decode(); i += 110 + ns; i += (-i) % 4
    body = d[i:i + fs]; i += fs; i += (-i) % 4
    if nm == 'TRAILER!!!': break
    if nm.lstrip('./') == 'stages.bound':
        f = body.decode().split()
        if len(f) != 2 or not f[1].isdigit(): sys.exit(f'stages.bound is {body!r}')
        print(int(f[1]) + 1800); sys.exit(0)
sys.exit('no stages.bound in overlay.cpio')
