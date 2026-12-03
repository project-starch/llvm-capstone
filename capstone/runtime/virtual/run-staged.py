#!/usr/bin/env python3
"""Run a staged application gate on one of three QEMU platforms: --route chooses, or the kit when it is absent.

trap_platform.py's boot (the evaluation's platform): QEMU virt with one hart and the trap-route CPU, the kit's busybox
initramfs as root, the stage directory as a read-only ext4 disk at /mnt/vm. The initramfs /init runs
/mnt/vm/gate.sh and powers off. No login, no module. --images names a directory with Image, fw_jump.elf and
initramfs.cpio.gz (a kit's images/). Without initramfs.cpio.gz the boot builds one from the default busybox base.
--kernel-arg words follow the platform's own, and a later word wins; capstone_vm.X words become sublet.X or drop out.
CAPSTONE_QEMU_CPU_EXTRA appends to the -cpu string, minus the deleted route's properties.

--route module: the module route's kit (virt-capstone, rootfs.ext2, a login, the stage as a read-only ext4 disk).

--route trap on the gates' trap kit (trap_gate.py: images/rootfs.cpio): virt, the kit's rootfs.cpio and the stage at
/mnt/vm in the initramfs, sublet.dom_wide_grants=1, no login, no module.

Without --route the kit decides, because the callers of each boot pass none: images/initramfs.cpio.gz is
trap_platform.py's kit, images/rootfs.cpio the gates' (trap_gate.py), and any other images/ the module route's,
unless a flag that only trap_platform.py's boot takes (--firmware --dtb --plugin --plugin-arg --icount --step-limit)
is given, which selects that boot. --route trap without images/rootfs.cpio is trap_platform.py's boot.
"""
import argparse
import fcntl
import os
from pathlib import Path
import select
import subprocess
import time
from qemu_lock import qemu_lock


def platform_only(a):
    """The flags given that only trap_platform.py's boot takes."""
    given = (('--firmware', a.firmware is not None), ('--dtb', a.dtb is not None), ('--plugin', a.plugin is not None),
             ('--plugin-arg', bool(a.plugin_arg)), ('--icount', a.icount is not None),
             ('--step-limit', a.step_limit is not None))
    return [flag for flag, on in given if on]


def boot_path(a):
    """'platform' (trap_platform.py), 'gate' (trap_gate.py) or 'module', from --route and the kit's images/."""
    if a.route == 'module':
        return 'module'
    if (a.images / 'initramfs.cpio.gz').is_file():
        return 'platform'
    if (a.images / 'rootfs.cpio').is_file():
        return 'gate'
    if a.route == 'trap' or platform_only(a):
        return 'platform'
    return 'module'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--route', choices=('module', 'trap'),
                   help="module: capstone_vm.ko on the module kit; trap: a trap kit. Default: the kit's (see above)")
    p.add_argument('--qemu', type=Path, required=True)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--firmware', type=Path, help="Override images/fw_jump.elf (trap_platform.py's boot)")
    p.add_argument('--dtb', type=Path,
                   help="Override platform device tree (qualification fixtures; trap_platform.py's boot)")
    p.add_argument('--stage', type=Path, required=True, help='Contains executable gate.sh and application resources')
    p.add_argument('--timeout', type=int, default=600)
    p.add_argument('--disk-mib', type=int,
                   help="The stage disk: module 1024 by default, trap_platform.py's sized from the stage; the gates' "
                        'trap kit stages in the initramfs and ignores it')
    p.add_argument('--memory', help="Guest RAM, as QEMU's -m takes it (default: module 2G, else the platform "
                                    "module's GUEST_MEMORY)")
    p.add_argument('--cpus', type=int, default=1, help='Guest CPUs: every route here runs one hart')
    p.add_argument('--kernel-arg', action='append', default=[],
                   help='Additional kernel command-line argument (repeatable)')
    p.add_argument('--work', type=Path, required=True, help='New output directory')
    p.add_argument("--exact-bounds", action=argparse.BooleanOptionalAction, default=False,
                   help="Run QEMU's exact-bounds profile. Option (iii) does not need it; it is kept so a suite can be run both ways as a two-sided control.")
    p.add_argument('--share', type=Path,
                   help='Directory exported to the guest over 9p (mount tag gate9p), for gates that need it')
    p.add_argument('--plugin', type=Path, help="Optional QEMU TCG profiling plugin (trap_platform.py's boot)")
    p.add_argument('--plugin-arg', action='append', default=[])
    p.add_argument('--icount', type=int, choices=range(11))
    p.add_argument('--step-limit', type=int,
                   help="the gate's per-step watchdog bound, s: the host stops a guest silent for longer (a hang; "
                        "trap_platform.py's boot)")
    a = p.parse_args()

    if a.cpus != 1:
        p.error('--cpus: every route here runs one hart')
    path = boot_path(a)
    if path != 'platform' and platform_only(a):
        p.error(f"{' '.join(platform_only(a))}: only trap_platform.py's boot takes it, and this is the "
                f"{'module route' if path == 'module' else 'gates trap kit (trap_gate.py)'}")
    if path == 'platform':
        return platform_boot(p, a)
    if path == 'gate':
        return gate_boot(p, a)
    return module_boot(a)


def platform_boot(p, a):
    """trap_platform.py's boot, as its own run-staged.py ran it."""
    import trap_platform
    if a.plugin_arg and not a.plugin:
        p.error('--plugin-arg needs --plugin')
    if any(',' in arg or '=' not in arg for arg in a.plugin_arg):
        p.error('--plugin-arg must be key=value without commas')

    cpu_extra = 'x-capstone-exact-bounds=true' if a.exact_bounds else ''
    if cpu_extra:
        os.environ['CAPSTONE_QEMU_CPU_EXTRA'] = ','.join(
            w for w in (os.environ.get('CAPSTONE_QEMU_CPU_EXTRA', '').strip(','), cpu_extra) if w)

    completed = trap_platform.boot(a.qemu, a.images, a.stage, a.work, a.timeout, a.kernel_arg, a.disk_mib,
                                   a.memory or trap_platform.GUEST_MEMORY, a.firmware, share=a.share, plugin=a.plugin,
                                   plugin_args=a.plugin_arg, icount=a.icount, dtb=a.dtb, log_prefix='run-staged',
                                   step_limit=a.step_limit)
    print(a.work / 'serial.log')
    # Completion only; each application gate must validate its own oracle.
    return 0 if completed else 1


def gate_boot(p, a):
    """The gates' trap kit (trap_gate.py): the stage in the initramfs, the gates' kernel words."""
    import trap_gate
    if a.share:
        p.error('--share: the trap kernel has no 9p; stage the files instead')
    completed = trap_gate.boot(a.qemu, a.images, a.stage, a.work, a.timeout,
                               [*trap_gate.GATE_KERNEL_WORDS, *a.kernel_arg], a.memory or trap_gate.GUEST_MEMORY,
                               a.exact_bounds, log_prefix='run-staged')
    print(a.work / 'serial.log')
    return 0 if completed else 1


def module_boot(a):
    """The module route's kit: login, the stage as a read-only ext4 disk at /dev/vdb."""
    a.disk_mib = 1024 if a.disk_mib is None else a.disk_mib
    a.memory = a.memory or '2G'
    a.work.mkdir(parents=True, exist_ok=False)
    disk = a.work / 'stage.ext4'
    with disk.open('wb') as f:
        f.truncate(a.disk_mib << 20)
    subprocess.run(['/sbin/mkfs.ext4', '-F', '-q', '-d', str(a.stage), str(disk)], check=True)
    cmd = [str(a.qemu), '-M', 'virt-capstone', '-m', a.memory, '-smp', '1',
           '-nographic', '-monitor', 'none', '-serial', 'stdio', '-snapshot',
           '-bios', str(a.images/'fw_jump.elf'), '-kernel', str(a.images/'Image'),
           '-append', ' '.join(['root=/dev/vda ro', *a.kernel_arg]),
           '-drive', f'file={a.images/"rootfs.ext2"},format=raw,id=hd0',
           '-device', 'virtio-blk-device,drive=hd0',
           '-drive', f'file={disk},format=raw,id=gate,readonly=on',
           '-device', 'virtio-blk-device,drive=gate', '-cpu',
           'rv64,sstc=false,h=false,sv48=false,sv57=false,x-capstone-u-mode=true']
    if a.exact_bounds:
        cmd[-1] += ",x-capstone-exact-bounds=true"
    # CAPSTONE_QEMU_CPU_EXTRA appends to the -cpu string, so a reference pin differing only in a CPU
    # property (svadu=false, say) needs no wrapper script. A wrapper was the alternative and it is
    # worse for the RECORD: virtualvm.platform() hashes kit/qemu-system-riscv64, so a wrapper makes
    # the recorded "qemu" hash the wrapper's rather than the binary's, and a reader cannot tell
    # which QEMU produced the cells. Empty by default, so an unset variable cannot change a
    # recorded run -- checked by building the string both ways.
    #
    # The resolved string is written into the work directory as well as printed, because a flag
    # that is not in the artifacts is not evidence: platform() records file hashes and never the
    # command line, so without cpu.txt a reader cannot tell svadu=false from svadu default.
    cpu_extra = os.environ.get('CAPSTONE_QEMU_CPU_EXTRA', '').strip()
    if cpu_extra:
        cmd[-1] += "," + cpu_extra.lstrip(',')
    a.work.mkdir(parents=True, exist_ok=True)
    (a.work / 'cpu.txt').write_text(cmd[-1] + "\n")
    print(f"run-staged: -cpu {cmd[-1]}", flush=True)
    if a.share:
        cmd += ['-virtfs', f'local,path={a.share.resolve()},mount_tag=gate9p,security_model=none,id=gate9p']
    completed = login = sent = False
    out = b''
    with qemu_lock(), (a.work/'serial.log').open('wb') as log:
        guest_env = dict(os.environ, TMPDIR=str(a.work.resolve()))
        guest = subprocess.Popen(cmd, env=guest_env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, bufsize=0)
        deadline = time.monotonic() + a.timeout
        try:
            while time.monotonic() < deadline:
                if not select.select([guest.stdout], [], [], 1)[0]:
                    if guest.poll() is not None:
                        break
                    continue
                data = os.read(guest.stdout.fileno(), 65536)
                if not data:
                    break
                log.write(data); log.flush()
                # Keep only the marker window; transcripts remain in the log.
                # Large network workloads must not repeatedly copy that log.
                out = (out + data)[-65536:]
                if not login and b'login:' in out:
                    guest.stdin.write(b'root\n'); guest.stdin.flush()
                    login = True; out = b''
                if login and not sent and b'# ' in out:
                    guest.stdin.write(b'mkdir -p /mnt/vm; mount -t ext4 -o ro /dev/vdb /mnt/vm && sh /mnt/vm/gate.sh\n')
                    guest.stdin.flush(); sent = True; out = b''
                if b'\nVIRTUAL_STAGED_DONE\r\n' in out:
                    completed = True
                    break
                if b'Kernel panic' in out or b'Oops' in out:
                    break
        finally:
            guest.terminate()
            try:
                guest.wait(timeout=5)
            except subprocess.TimeoutExpired:
                guest.kill(); guest.wait()
    print(a.work/'serial.log')
    # Completion only; each application gate must validate its own oracle.
    return 0 if completed else 1


if __name__ == '__main__':
    raise SystemExit(main())
