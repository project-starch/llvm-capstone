#!/usr/bin/env python3
"""twin-attrib.py IMGDIR OUTDIR CONFIG GROUP...: the attribution kit's twin replay (runtime lane, 2026-11-30; PREREG.md).

Boots each group's Image (IMGDIR/<CONFIG>-<group>/Image, its initramfs built in) on qemu-crv with the Line B
profile of the campaign twins (boot-long.py's trap-route cpu properties, sstc=false), 962M, the keep-tags generic
OpenSBI of the twins (sbi-keep-run fw-y), and captures the console to OUTDIR/<CONFIG>-<group>/boot.log. CONFIG A3 (the
Full kernel) gets the campaign's sublet.dom_binfmt=1 bootarg; A2 (the Plain kernel) the Plain arm's command line. A functional replay and the hash
reference: the twin's time is not a prediction of the board's. Takes the shared QEMU lock once for all groups and
bounds each boot at 7,200 s (x264b at 14,400 s)."""
import os, select, subprocess, sys, time
H = os.environ['CAPSTONE_HDD']
sys.path.insert(0, H + '/c4/wt-zcb9o/capstone/runtime/virtual')
os.environ.setdefault('CAPSTONE_QEMU_LOCK', os.path.expanduser('~/.capstone-locks/qemu.lock'))
from qemu_lock import qemu_lock


def boot(img, out, bound):
    os.makedirs(out, exist_ok=True)
    cpu = 'rv64,sstc=false,x-capstone-trap-route=true,x-capstone-supervisor-refs=true,x-capstone-raw-moves=true'
    app = 'console=ttyS0 earlycon=sbi rdinit=/init panic=-1' + (' sublet.dom_binfmt=1' if CONFIG == 'A3' else '')
    cmd = [H + '/qemu-crv/build/qemu-system-riscv64', '-M', 'virt', '-m', '962M', '-smp', '1', '-nographic',
           '-cpu', cpu, '-bios', H + '/sbi-keep-run/fw-y/platform/generic/firmware/fw_jump.elf',
           '-kernel', img, '-append', app]
    t0 = time.time()
    log = open(f'{out}/boot.log', 'wb')
    log.write(('# ' + ' '.join(cmd) + '\n').encode())
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    why = 'bound'
    while time.time() - t0 < bound:
        r, _, _ = select.select([p.stdout], [], [], 2)
        if r:
            d = os.read(p.stdout.fileno(), 65536)
            if not d:
                why = 'exited'
                break
            log.write(d)
            log.flush()
    if p.poll() is None:
        p.kill()
    rc = p.wait()
    log.close()
    return why, rc, int(time.time() - t0)


def main():
    global CONFIG
    imgdir, outdir, CONFIG, groups = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    assert CONFIG in ('A2', 'A3'), CONFIG
    print(time.strftime('%T'), 'waiting for the lock', flush=True)
    with qemu_lock():
        for g in groups:
            why, rc, s = boot(f'{imgdir}/{CONFIG}-{g}/Image', f'{outdir}/{CONFIG}-{g}', 14400 if g == 'x264b' else 7200)
            print(time.strftime('%T'), g, 'end', why, 'rc', rc, 'after', s, 's', flush=True)


main()
