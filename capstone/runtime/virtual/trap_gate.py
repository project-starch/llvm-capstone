#!/usr/bin/env python3
"""The trap route's platform (Line B) for the gate runners: a kit, one QEMU boot of a stage, and the guest lines
that stand where the module route's insmod and rmmod stood.

This is not trap_platform.py. That module is the evaluation's platform (the corpus tools, virtualvm.py,
run-evaluation.sh): its kit holds images/initramfs.cpio.gz and its boot mounts the stage as an ext4 disk, for a kernel
with ext4. This one serves the virtual gates (gates/run-arm.sh ROUTE=trap and the runners' --route trap) on the
board's trap kernel, which has no ext4: its kit holds images/rootfs.cpio and its boot puts the stage in the
initramfs. The two share the launcher (adapter/capstone-vexec, trap-vexec.sh) and the kernel words.

On the trap route a protected program is an ordinary Linux process. The kernel's .dom loader (kernel parameter
sublet.dom_binfmt=1) loads the image itself; system calls, faults and interrupts go to the kernel, and the firmware
keeps register tags. No module, no supervisor slots, no launcher binary. A Sublet fault ends the program with SIGSEGV
and one kernel line (arch/riscv/kernel/sublet_trap.c),

  sublet: fault cause=C pc=0x.. address=0x.. pid=N comm=NAME ra=0x.. fp=0x.. entry=0x.. code=0x..-0x..

and the kit's capstone-vexec (trap-vexec.sh, a shell script) runs an image as its child, ends the way it ended, and
rebuilds from that line the launcher's line the runners and the judges parse:

  capstone-exec: domain fault cause=C pc=0x.. address=0x.. ra=0x.. fp=0x.. entry=0x.. code=0x..-0x.. image=IMAGE

entry= is where the kernel placed the image's ELF entry point (_start), not domain_main as on the module route.

A TRAP KIT is a directory of real files (make-kit below writes one):
  qemu-system-riscv64
  images/Image             a kernel with CONFIG_RISCV_CAPSTONE_TRAP and the .dom loader
  images/fw_jump.elf       firmware that keeps register tags across M traps
  images/rootfs.cpio       the base root filesystem, an uncompressed newc archive with busybox
  adapter/capstone-vexec   trap-vexec.sh
  adapter/capstone-job     runtime/linux/job.c built static for the guest (the memcached gate's job record)
  SHA256SUMS, PROVENANCE
A module-route kit has images/rootfs.ext2 and adapter/module/capstone_vm.ko instead; check_images() refuses one, and
so it refuses trap_platform.py's kit (images/initramfs.cpio.gz, no rootfs.cpio).

THE STAGE. The gates' trap kernel (the board's FPGA kernel, kcf) has no ext4, so the stage is not a disk as on the
module route. Each boot's -initrd is the kit's rootfs.cpio followed by an overlay (newc, every entry owned by root)
that holds /init and the stage at /stage. /init mounts proc, sysfs, devtmpfs and a tmpfs /tmp, brings up lo, mounts a
tmpfs at /mnt/vm and copies the stage into it, runs /mnt/vm/gate.sh from /mnt/vm and powers off. /mnt/vm is a tmpfs
mount of its own, writable, so a protected program started there may hold it as its directory grant whatever the
root filesystem is (resource.h: the initial cwd is the grant, it must be tmpfs, ext4 or 9p, and / is refused). A
program reaches /tmp, /usr and the null, zero and urandom devices only with sublet.dom_wide_grants=1, which every gate
boot passes (GATE_KERNEL_WORDS).

THE ROUTE LINE. The host hashes the Image it boots and bakes the hash into the guest's admit lines, which print
`TRAP_ROUTE:<sha256>` only after the guest has checked that its kernel admits protected programs (capstone-vexec
--platform). run-arm.sh reads the lines back against the kit's images/Image, as it reads SUPERVISOR_SLOTS lines on
the module route.

  trap_gate.py make-kit KIT --qemu Q --firmware FW --kernel IMAGE --rootfs CPIO --cross-cc GCC
  trap_gate.py check-image IMAGE...      the dom_parse preflight (exit 1 on a refusal)
"""
import argparse
import hashlib
import os
import re
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qemu_lock import qemu_lock  # noqa: E402

ROUTES = ('module', 'trap')
QEMU_FILE = 'qemu-system-riscv64'
IMAGE_FILES = ('Image', 'fw_jump.elf', 'rootfs.cpio')
LAUNCHER = 'capstone-vexec'
JOB = 'capstone-job'
LAUNCHER_SOURCE = HERE / 'trap-vexec.sh'
JOB_SOURCE = HERE.parent / 'linux/job.c'

# The kernel parameters of the trap route. sublet-table.c, resource.h and binfmt.h are built in with
# MODULE_PARAM_PREFIX "sublet."; captag.c keeps its object name. Read on a twin boot, not guessed: see the kit check.
PARAMETERS = '/sys/module/sublet/parameters'
CAPTAG_PARAMETERS = '/sys/module/captag/parameters'
CONSOLE_WORDS = ('console=ttyS0', 'earlycon=sbi', 'rdinit=/init', 'panic=-1')
LOADER_WORD = 'sublet.dom_binfmt=1'
WIDE_GRANTS = 'sublet.dom_wide_grants=1'
GATE_KERNEL_WORDS = (WIDE_GRANTS,)
GUEST_MEMORY = '2G'
# The QEMU twin of the board's trap kernel (trapk/run-trap-q-long.sh, nested's twin-ft.sh): one hart, sstc off.
CPU_MODEL = 'rv64'
CPU_PROPERTIES = ('sstc=false', 'x-capstone-trap-route=true', 'x-capstone-supervisor-refs=true',
                  'x-capstone-raw-moves=true')
# CPU properties that only the module route has. A trap boot that names one is refused, not silently changed.
MODULE_CPU_PROPERTIES = ('x-capstone-supervisor-slots', 'x-capstone-u-mode', 'x-capstone-test-csrs',
                         'x-capstone-checked-copy', 'x-capstone-context-transport', 'x-capstone-ids')

INIT_UP = 'TRAP-INIT: up'
INIT_GATE = 'TRAP-INIT: gate status '
INIT_SCRIPT = f"""#!/bin/sh
# The trap route's /init for a gate stage (trap_gate.py): mount, copy /stage into a tmpfs at /mnt/vm, run its
# gate.sh from there, power off.
/bin/busybox mkdir -p /proc /sys /dev /tmp /mnt/vm
/bin/busybox mount -t proc proc /proc
/bin/busybox mount -t sysfs sys /sys
/bin/busybox mount -t devtmpfs dev /dev 2>/dev/null
/bin/busybox mount -t tmpfs tmpfs /tmp
export PATH=/bin:/sbin:/usr/bin:/usr/sbin HOME=/root
ifconfig lo 127.0.0.1 up 2>/dev/null || ip link set lo up 2>/dev/null
mount -t tmpfs -o mode=755 tmpfs /mnt/vm && cp -a /stage/. /mnt/vm/ || echo "TRAP-INIT: stage copy failed"
echo "{INIT_UP}, kernel $(uname -r), uid $(id -u)"
if [ -f /mnt/vm/gate.sh ]; then
    cd /mnt/vm && sh /mnt/vm/gate.sh
    echo "{INIT_GATE}$?"
else
    echo "TRAP-INIT: no gate.sh"
fi
cd /
sync
poweroff -f
"""


# ---- the kit -------------------------------------------------------------------------------------------------------

def check_images(images):
    """{Image, fw_jump.elf, rootfs.cpio} of a trap kit's images/ directory; refuses a module-route one."""
    images = Path(images)
    paths = {n: images / n for n in IMAGE_FILES}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        hint = (' (a module-route kit: images/rootfs.ext2)' if (images / 'rootfs.ext2').exists() else
                " (trap_platform.py's kit: images/initramfs.cpio.gz; the gates boot trap_gate.py's)"
                if (images / 'initramfs.cpio.gz').exists() else '')
        raise FileNotFoundError(f'not a trap kit: missing {", ".join(missing)}{hint}')
    return paths


def refuse_trap_kit(images, parser, why):
    """For a runner of the module route only: refuse a trap kit's images/ (rootfs.cpio, no rootfs.ext2) before any
    work, through PARSER.error, rather than failing later on the module files the trap kit lacks. WHY names the
    reason the runner has no trap route."""
    images = Path(images) if images else None
    if images and (images / 'rootfs.cpio').is_file() and not (images / 'rootfs.ext2').exists():
        parser.error(f'{images} is a trap kit; this runner is of the module route only ({why})')


def check_adapter(adapter, job=False):
    """adapter/capstone-vexec must be trap-vexec.sh (a shell script), never the module route's launcher binary."""
    launcher = Path(adapter) / LAUNCHER
    head = launcher.read_bytes()[:64] if launcher.is_file() else b''
    if not head.startswith(b'#!') or b'sh' not in head.split(b'\n', 1)[0]:
        raise ValueError(f'{launcher}: not the trap route\'s capstone-vexec (trap-vexec.sh); a module-route kit?')
    if job and not (Path(adapter) / JOB).is_file():
        raise FileNotFoundError(f'{Path(adapter) / JOB}: the trap kit\'s capstone-job is missing')
    return launcher


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def kernel_sha256(images):
    return sha256(Path(images) / 'Image')


def make_kit(kit, qemu, firmware, kernel, rootfs, cross_cc, provenance=''):
    """Write a trap kit into a fresh directory, every file a copy (run-arm.sh refuses symlinks in a platform)."""
    kit = Path(kit)
    if kit.exists():
        raise FileExistsError(f'{kit} exists; a kit is written into a fresh directory')
    (kit / 'images').mkdir(parents=True)
    (kit / 'adapter').mkdir()
    shutil.copyfile(qemu, kit / QEMU_FILE)
    (kit / QEMU_FILE).chmod(0o755)
    shutil.copyfile(kernel, kit / 'images/Image')
    shutil.copyfile(firmware, kit / 'images/fw_jump.elf')
    data = Path(rootfs).read_bytes()
    if not data.startswith(b'070701'):
        raise ValueError(f'{rootfs}: not an uncompressed newc cpio archive')
    (kit / 'images/rootfs.cpio').write_bytes(data)
    shutil.copyfile(LAUNCHER_SOURCE, kit / 'adapter' / LAUNCHER)
    (kit / 'adapter' / LAUNCHER).chmod(0o755)
    subprocess.run([str(cross_cc), '-static', '-O2', '-Wall', '-o', str(kit / 'adapter' / JOB), str(JOB_SOURCE)],
                   check=True)
    lines = [f'{n} {sha256(p)}' for n, p in (('qemu', qemu), ('firmware', firmware), ('kernel', kernel),
                                               ('rootfs', rootfs), ('cross_cc', cross_cc))]
    (kit / 'PROVENANCE').write_text('\n'.join(lines + ([provenance] if provenance else [])) + '\n')
    files = sorted(str(p.relative_to(kit)) for p in kit.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    sums = subprocess.run(['sha256sum', *files], cwd=kit, capture_output=True, text=True, check=True).stdout
    (kit / 'SHA256SUMS').write_text(sums)
    return kit


# ---- the boot ------------------------------------------------------------------------------------------------------

def cpu_string(exact_bounds=False, extra=None):
    """QEMU's -cpu value: the twin's properties, CAPSTONE_QEMU_CPU_EXTRA appended. A module-route property is refused."""
    if extra is None:
        extra = os.environ.get('CAPSTONE_QEMU_CPU_EXTRA', '')
    words = [CPU_MODEL, *CPU_PROPERTIES] + (['x-capstone-exact-bounds=true'] if exact_bounds else [])
    for word in (w.strip() for w in extra.split(',')):
        if not word:
            continue
        if word.partition('=')[0] in MODULE_CPU_PROPERTIES:
            raise ValueError(f'CPU property {word} belongs to the module route, not the trap route')
        words.append(word)
    return ','.join(words)


def kernel_arguments(extra=()):
    """The kernel command line. A capstone_vm.X word names a module parameter, which the trap route does not have."""
    words = [*CONSOLE_WORDS, LOADER_WORD]
    for word in extra:
        if word.startswith('capstone_vm.'):
            raise ValueError(f'kernel word {word} is a module parameter; the trap route has none')
        words.append(word)
    return words


def newc(entries):
    """A newc cpio archive of [(name, mode, data)], every entry owned by root, mtime 0, ending in its trailer."""
    out = bytearray()

    def pad():
        out.extend(b'\0' * (-len(out) % 4))
    for ino, (name, mode, data) in enumerate(list(entries) + [('TRAILER!!!', 0, b'')], 1):
        raw = name.encode() + b'\0'
        fields = (ino if name != 'TRAILER!!!' else 0, mode, 0, 0, 1 if not (mode & 0o40000) else 2, 0, len(data),
                  0, 0, 0, 0, len(raw), 0)
        out.extend(b'070701' + b''.join(b'%08X' % f for f in fields))
        out.extend(raw)
        pad()
        out.extend(data)
        pad()
    return bytes(out)


def overlay(stage, init_text=INIT_SCRIPT):
    """The overlay entries: /init and the stage directory as /stage, modes kept, files copied (no symlinks)."""
    stage = Path(stage)
    entries = [('init', 0o100755, init_text.encode()), ('stage', 0o40755, b''), ('mnt', 0o40755, b''),
               ('mnt/vm', 0o40755, b'')]
    for path in sorted(stage.rglob('*')):
        rel = 'stage/' + str(path.relative_to(stage))
        if path.is_symlink():
            raise ValueError(f'{path}: the stage holds a symlink; stage the file itself')
        if path.is_dir():
            entries.append((rel, 0o40000 | (path.stat().st_mode & 0o7777), b''))
        else:
            entries.append((rel, 0o100000 | (path.stat().st_mode & 0o7777), path.read_bytes()))
    return entries


def boot(qemu, images, stage, work, timeout=600, kernel_args=(), memory=GUEST_MEMORY, exact_bounds=False,
         done=('VIRTUAL_STAGED_DONE',), log_prefix='trap'):
    """Boot once on the trap kit's images with STAGE at /mnt/vm; serial log in WORK. True when a DONE line arrived.

    Writes WORK/initrd.cpio (the kit's rootfs.cpio, then the overlay), cmdline.txt, cpu.txt and kernel.sha256."""
    paths = check_images(images)
    stage, work = Path(stage), Path(work)
    work.mkdir(parents=True, exist_ok=False)
    if not (stage / 'gate.sh').is_file():
        raise FileNotFoundError(f'{stage}/gate.sh')
    initrd = work / 'initrd.cpio'
    with initrd.open('wb') as f:
        f.write(paths['rootfs.cpio'].read_bytes())
        f.write(newc(overlay(stage)))
    append = kernel_arguments(kernel_args)
    cpu = cpu_string(exact_bounds)
    cmd = [str(qemu), '-M', 'virt', '-m', memory, '-smp', '1', '-nographic', '-monitor', 'none', '-serial', 'stdio',
           '-cpu', cpu, '-bios', str(paths['fw_jump.elf']), '-kernel', str(paths['Image']), '-initrd', str(initrd),
           '-append', ' '.join(append)]
    (work / 'cpu.txt').write_text(cpu + '\n')
    (work / 'cmdline.txt').write_text(' '.join(cmd) + '\n')
    (work / 'kernel.sha256').write_text(sha256(paths['Image']) + '\n')
    print(f'{log_prefix}: -cpu {cpu}', flush=True)
    print(f'{log_prefix}: -append {" ".join(append)}', flush=True)
    return drive(cmd, work, timeout, done)


def drive(cmd, work, timeout, done):
    """QEMU under the shared lock until a DONE line, a panic, an Oops, the power-off or the timeout. No guest input."""
    markers = [f'\n{d}\r\n'.encode() for d in done]
    stops = (b'Kernel panic', b'Oops', b'reboot: Power down')
    completed = False
    window = b''
    with qemu_lock(), (Path(work) / 'serial.log').open('wb') as log:
        guest = subprocess.Popen(cmd, env=dict(os.environ, TMPDIR=str(Path(work).resolve())), stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                if not select.select([guest.stdout], [], [], 1)[0]:
                    if guest.poll() is not None:
                        break
                    continue
                data = os.read(guest.stdout.fileno(), 65536)
                if not data:
                    break
                log.write(data)
                log.flush()
                window = (window + data)[-65536:]
                if any(m in window for m in markers):
                    completed = True
                    break
                if any(s in window for s in stops):
                    break
        finally:
            if guest.poll() is None:
                guest.terminate()
            try:
                guest.wait(timeout=5)
            except subprocess.TimeoutExpired:
                guest.kill()
                guest.wait()
    return completed


# ---- the guest lines that stand where insmod and rmmod stood -------------------------------------------------------

def admit(kernel_sha, prefix=''):
    """In place of `insmod capstone_vm.ko`: lower the console level (the kernel's fault lines stay in the ring buffer,
    where capstone-vexec reads them, and cannot splice into the program's output), refuse to go on unless the kernel
    admits protected programs, print the loader's parameters, then the route line with the Image's hash."""
    return '\n'.join([
        'dmesg -n 1',
        f'./{LAUNCHER} --platform > /tmp/trap-platform.txt 2>&1 || '
        f'{{ cat /tmp/trap-platform.txt; echo {prefix}TRAP_ADMIT:refused; exit 1; }}',
        'cat /tmp/trap-platform.txt',
        f'echo TRAP_ROUTE:{kernel_sha}'])


def leave_status():
    """A guest shell command whose status stands where rmmod's stood: 0 when no protected context is left.
    sublet.live_contexts counts the contexts the kernel holds (sublet-table.c); every launch has ended by now."""
    return f'[ "$(cat {PARAMETERS}/live_contexts 2>/dev/null)" = 0 ]'


def leave(prefix=''):
    """In place of `rmmod capstone_vm; echo <PREFIX>CLEANUP:$?`."""
    return '\n'.join([f'echo "{prefix}LIVE_CONTEXTS:$(cat {PARAMETERS}/live_contexts 2>/dev/null || echo absent)"',
                      leave_status(), f'echo {prefix}CLEANUP:$?'])


def substitute(script, old, new):
    """SCRIPT with OLD replaced by NEW, asserting OLD occurs exactly once: a guest script edited for the trap route
    must not silently keep a module line, nor lose one twice."""
    if script.count(old) != 1:
        raise AssertionError(f'{old!r} occurs {script.count(old)} times in the guest script, not once')
    return script.replace(old, new)


def add_route_argument(parser):
    parser.add_argument('--route', choices=ROUTES, default='module',
                        help='module: load capstone_vm.ko on a module kit (default); trap: the trap kit, where the '
                             "kernel's .dom loader runs every image (trap_gate.py)")


ROUTE_LINE = re.compile(r'^TRAP_ROUTE:(\S*)\s*$', re.M)


def route_lines(log):
    return ROUTE_LINE.findall(log)


def route_verified(log, kernel_sha, count=None):
    """Every TRAP_ROUTE line names the booted Image, and there is at least one (exactly COUNT, one per boot, when
    the caller knows how many it made). The trap route's counterpart of memory_mode.verified."""
    found = route_lines(log)
    return bool(found) and all(v == kernel_sha for v in found) and (count is None or len(found) == count)


# ---- the image preflight -------------------------------------------------------------------------------------------

DOM_REQ_MAGIC = 0x5145524D4F445043   # 'CPDOMREQ' in memory (runtime/domain/domreq.S)


def check_image(path):
    """Problems (a list of strings) with PATH as an image the trap loader admits, by dom_parse's own checks
    (arch/riscv/kernel/sublet/binfmt.h): ELF64 LE, e_machine 259, ET_EXEC, two PT_LOAD and no PT_INTERP/PT_DYNAMIC,
    text R+X with filesz == memsz, data R+W starting where text ends, page-aligned, the entry in text, and at most one
    .capstone_domreq, which must then be 24 bytes, start with the magic and ask for a stack inside its data. The
    loader does not require the section, and the trap SDK's images (capstone-cc) carry none. A module-route image
    (.capstone_virtual, CPONVVM7) is refused too: its start code is the module launcher's."""
    import struct
    data = Path(path).read_bytes()
    problems = []
    if len(data) < 64 or data[:4] != b'\x7fELF' or data[4] != 2 or data[5] != 1:
        return ['not an ELF64 little-endian file']
    (e_type, e_machine, _, e_entry, e_phoff, e_shoff, _, _, e_phentsize, e_phnum, e_shentsize, e_shnum,
     e_shstrndx) = struct.unpack_from('<HHIQQQIHHHHHH', data, 16)
    if e_machine != 259 or e_type != 2:
        problems.append(f'e_machine {e_machine} e_type {e_type} (want 259, ET_EXEC)')
    loads = []
    for i in range(e_phnum):
        p_type, p_flags, p_offset, p_vaddr, _, p_filesz, p_memsz, _ = struct.unpack_from('<IIQQQQQQ', data,
                                                                                          e_phoff + i * e_phentsize)
        if p_type in (2, 3):
            problems.append('PT_DYNAMIC or PT_INTERP')
        if p_type == 1:
            loads.append((p_flags, p_offset, p_vaddr, p_filesz, p_memsz))
    if len(loads) != 2:
        problems.append(f'{len(loads)} PT_LOAD segments (want 2)')
    else:
        (tf, to, tv, tfs, tms), (df, do, dv, _, _) = loads
        if tf != 5 or df != 6:
            problems.append('segment permissions are not text R+X, data R+W')
        if (to | tv | tms | do | dv) & 4095:
            problems.append('a segment is not page-aligned')
        if tfs != tms or dv != tv + tms:
            problems.append('text has a gap, or data does not start where text ends')
        if not tv <= e_entry < tv + tms:
            problems.append('entry outside text')
    names_off = struct.unpack_from('<IIQQQQIIQQ', data, e_shoff + e_shstrndx * e_shentsize)[4]
    sections = {}
    for i in range(e_shnum):
        sh_name, sh_type, _, _, sh_offset, sh_size = struct.unpack_from('<IIQQQQ', data, e_shoff + i * e_shentsize)
        name = data[names_off + sh_name:data.index(b'\0', names_off + sh_name)].decode(errors='replace')
        sections.setdefault(name, []).append((sh_type, sh_offset, sh_size))
    if '.capstone_virtual' in sections:
        problems.append('a module-route image (a .capstone_virtual section, CPONVVM7)')
    reqs = sections.get('.capstone_domreq', [])
    if len(reqs) > 1:
        problems.append(f'{len(reqs)} .capstone_domreq sections')
    for sh_type, off, size in reqs[:1]:
        if sh_type != 1 or size != 24:
            problems.append('.capstone_domreq is not 24 bytes of PROGBITS')
        else:
            magic, data_bytes, stack = struct.unpack_from('<QQQ', data, off)
            if magic != DOM_REQ_MAGIC or data_bytes < 256 or not stack or stack > data_bytes - 256:
                problems.append('.capstone_domreq magic or sizes refused')
    return problems


def require_image(path, parser=None):
    """argparse-friendly: exit through PARSER.error (or raise) when PATH is not a trap-route image."""
    problems = check_image(path)
    if problems:
        message = f'{path}: not a trap-route image: ' + '; '.join(problems)
        if parser:
            parser.error(message)
        raise ValueError(message)


# ---- the command line ----------------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    kit = sub.add_parser('make-kit', help='write a trap kit into a fresh directory')
    kit.add_argument('kit', type=Path)
    for name in ('qemu', 'firmware', 'kernel', 'rootfs', 'cross-cc'):
        kit.add_argument('--' + name, type=Path, required=True)
    kit.add_argument('--provenance', default='', help='a free-text line for PROVENANCE (where the inputs came from)')
    check = sub.add_parser('check-image', help='the dom_parse preflight of trap-route images')
    check.add_argument('images', nargs='+', type=Path)
    a = p.parse_args()
    if a.command == 'make-kit':
        make_kit(a.kit, a.qemu, a.firmware, a.kernel, a.rootfs, a.cross_cc, a.provenance)
        print((a.kit / 'SHA256SUMS').read_text(), end='')
        return 0
    bad = 0
    for image in a.images:
        problems = check_image(image)
        print(f'{image}: ' + ('OK' if not problems else 'REFUSED: ' + '; '.join(problems)))
        bad += bool(problems)
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
