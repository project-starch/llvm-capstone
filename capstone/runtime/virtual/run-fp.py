#!/usr/bin/env python3
"""Qualify hardware floating point in a virtual-C application (fp-contract.c)."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import memory_mode
import trap_platform

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('adapter', 'application', 'qemu', 'images', 'work'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--timeout', type=int, default=180)
    p.add_argument('--exact-bounds', action=argparse.BooleanOptionalAction, default=False,
                   help="Run QEMU's exact-bounds profile. Option (iii) does not need it; "
                        "it is kept so a suite can be run both ways as a two-sided control.")
    p.add_argument('--unpinned', action='store_true', help='load the module with unpinned=1 and require it to report so')
    trap_platform.add_route_argument(p)
    a = p.parse_args()
    trap = a.route == 'trap'
    if trap:
        if a.unpinned:
            p.error('--unpinned is a module parameter; the trap route has none')
        trap_platform.check_images(a.images)
        trap_platform.check_adapter(a.adapter)
        trap_platform.require_image(a.application, p)
    a.work.mkdir(parents=True, exist_ok=False)
    stage = a.work/'stage'
    stage.mkdir()
    paths = dict(launcher=a.adapter/'capstone-vexec', module=a.adapter/'module/capstone_vm.ko',
                 application=a.application, qemu=a.qemu, source=HERE/'fp-contract.c')
    paths.update({name: a.images/name for name in ('Image', 'fw_jump.elf', 'rootfs.ext2')})
    if trap:
        del paths['module'], paths['rootfs.ext2']
        paths['rootfs.cpio'] = a.images/'rootfs.cpio'
    for key, name in [('launcher', 'capstone-vexec'), ('module', 'capstone_vm.ko'), ('application', 'fp.dom')]:
        if key in paths:
            shutil.copy2(paths[key], stage/name)
    gate = '''#!/bin/sh
cd /mnt/vm || exit 1
dmesg -n 1
insmod capstone_vm.ko''' + memory_mode.args(a.unpinned) + ''' || exit 1
''' + memory_mode.echo('FP_') + '''
CAPSTONE_EXEC_DIAGNOSTICS=1 ./capstone-vexec fp.dom
echo FP_EXIT:$?
rmmod capstone_vm
echo FP_CLEANUP:$?
echo VIRTUAL_STAGED_DONE
'''
    if trap:
        # insmod and the mode lines: the admission check and the route line; rmmod: no protected context is left.
        kernel = trap_platform.kernel_sha256(a.images)
        gate = trap_platform.substitute(gate, 'insmod capstone_vm.ko' + memory_mode.args(a.unpinned) + ' || exit 1\n'
                                        + memory_mode.echo('FP_') + '\n', trap_platform.admit(kernel, 'FP_') + '\n')
        gate = trap_platform.substitute(gate, 'rmmod capstone_vm\necho FP_CLEANUP:$?\n', trap_platform.leave('FP_') + '\n')
    (stage/'gate.sh').write_text(gate)
    run = subprocess.run([sys.executable, str(HERE/'run-staged.py'), '--qemu', str(a.qemu.resolve()),
                          '--images', str(a.images.resolve()), '--stage', str(stage),
                          '--work', str(a.work/'guest'), '--timeout', str(a.timeout)] + (['--exact-bounds'] if a.exact_bounds else ['--no-exact-bounds'])
                         + (['--route', 'trap'] if trap else []))
    log = (a.work/'guest/serial.log').read_text(errors='replace').replace('\r', '')
    checks = {name: log.count('VIRTUAL_FP_OK ' + name) == 1 for name in
              ('hardware_fresh_environment', 'rounding_modes', 'exception_flags_and_environment',
               'libm_follows_hardware', 'thread_inherits_then_keeps_its_own',
               'signal_handler_leaves_environment', 'split_results_through_pointers')}
    checks['no_failure'] = 'VIRTUAL_FP_FAIL' not in log and log.count('VIRTUAL_FP_DONE failures=0') == 1
    checks['exit'] = log.count('FP_EXIT:0') == 1
    if trap:
        checks['trap_route_verified'] = trap_platform.route_verified(log, kernel, 1)
    else:
        checks['memory_mode_verified'] = memory_mode.verified(log, a.unpinned, 1)
    checks['cleanup'] = run.returncode == 0 and log.count('FP_CLEANUP:0') == 1
    record = dict(status='PASS' if all(checks.values()) else 'FAIL', tests=checks, unpinned=a.unpinned, route=a.route,
                  harts=1, virtual_vm_abi=5 if a.exact_bounds else 3, input_sha256={name: sha(path) for name, path in paths.items()},
                  gate_sha256=hashlib.sha256(gate.encode()).hexdigest(), runner_sha256=sha(Path(__file__)))
    (a.work/'result.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))
    return 0 if record['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
