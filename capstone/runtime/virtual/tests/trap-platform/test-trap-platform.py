#!/usr/bin/env python3
"""Host test of trap_platform.py: every refusal fires on the case that must trip it, and passes the case that must not.

  python3 capstone/runtime/virtual/tests/trap-platform/test-trap-platform.py

  1. The initramfs overlay (newc): host cpio extracts it to the stage's bytes and modes under /stage, and every entry
     names uid 0 and gid 0 (a user-owned setuid busybox ran with that user's euid on 2026-11-25).
  2. The boot words: a module-route CPU property or kernel parameter is refused; the trap route's own are kept.
  3. substitute() refuses an edit that matches no line or two.
  4. route_verified(): the route lines must name the booted Image, one per boot.
  5. check_image() (the dom_parse preflight) on synthesized ELF images: the trap shape passes, with or without a valid
     .capstone_domreq; a module-route image (.capstone_virtual), another machine, a third PT_LOAD and a bad
     .capstone_domreq are refused.
  6. check_images() refuses a module-route images/ directory, and check_adapter() the module launcher.
"""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import trap_platform as tp  # noqa: E402

failed = 0
total = 0


def check(name, ok):
    global failed, total
    total += 1
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}")


def raises(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except (ValueError, AssertionError, FileNotFoundError):
        return True
    return False


def elf(machine=259, loads=2, virtual=False, domreq=None):
    """A minimal executable in the shape dom_parse admits: text R+X at 0x10000 (one page, filesz == memsz), data R+W
    right after it, the entry in text, and the section names given."""
    names = b'\0.shstrtab\0' + (b'.capstone_virtual\0' if virtual else b'') + (b'.capstone_domreq\0' if domreq else b'')
    body = bytearray(0x2010)
    extra = []
    if virtual:
        extra.append((names.index(b'.capstone_virtual'), b'CPONVVM7'))
    if domreq:
        extra.append((names.index(b'.capstone_domreq'), struct.pack('<QQQ', *domreq)))
    names_off = len(body)
    body += names
    section_data = []
    for name, data in extra:
        section_data.append((name, len(body), data))
        body += data
    body += b'\0' * (-len(body) % 8)
    shoff = len(body)
    sections = [struct.pack('<IIQQQQIIQQ', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                struct.pack('<IIQQQQIIQQ', 1, 3, 0, 0, names_off, len(names), 0, 0, 1, 0)]
    sections += [struct.pack('<IIQQQQIIQQ', name, 1, 0, 0, off, len(data), 0, 0, 8, 0) for name, off, data in section_data]
    phdrs = [struct.pack('<IIQQQQQQ', 1, 5, 0x1000, 0x10000, 0x10000, 0x1000, 0x1000, 0x1000),
             struct.pack('<IIQQQQQQ', 1, 6, 0x2000, 0x11000, 0x11000, 0x10, 0x100, 0x1000)]
    if loads == 3:
        phdrs.append(struct.pack('<IIQQQQQQ', 1, 4, 0x2000, 0x20000, 0x20000, 0x10, 0x10, 0x1000))
    header = (b'\x7fELF' + bytes([2, 1, 1, 0]) + bytes(8) +
              struct.pack('<HHIQQQIHHHHHH', 2, machine, 1, 0x10000, 64, shoff, 0, 64, 56, len(phdrs), 64,
                          len(sections), 1))
    body[:64 + 56 * len(phdrs)] = header + b''.join(phdrs)
    return bytes(body) + b''.join(sections)


def main():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        # 1. the overlay
        stage = t / 'stage'
        (stage / 'sub').mkdir(parents=True)
        (stage / 'run.dom').write_bytes(b'\x7fELF image bytes')
        (stage / 'run.dom').chmod(0o755)
        (stage / 'sub/data.txt').write_text('data\n')
        (stage / 'sub/data.txt').chmod(0o644)
        archive = tp.newc(tp.overlay(stage))
        out = t / 'out'
        out.mkdir()
        rc = subprocess.run(['cpio', '-idm', '--quiet'], cwd=out, input=archive).returncode
        check('overlay: host cpio extracts it', rc == 0)
        check('overlay: the stage is at /stage with its bytes',
              (out / 'stage/run.dom').read_bytes() == b'\x7fELF image bytes' and
              (out / 'stage/sub/data.txt').read_text() == 'data\n')
        check('overlay: modes kept (0755 image, 0644 data)',
              (out / 'stage/run.dom').stat().st_mode & 0o777 == 0o755 and
              (out / 'stage/sub/data.txt').stat().st_mode & 0o777 == 0o644)
        check('overlay: /init is the trap init, executable',
              (out / 'init').read_text() == tp.INIT_SCRIPT and (out / 'init').stat().st_mode & 0o111 == 0o111)
        owners, pos = [], 0
        while pos < len(archive):
            fields = [int(archive[pos + 6 + 8 * i:pos + 14 + 8 * i], 16) for i in range(13)]
            namesize, filesize = fields[11], fields[6]
            name = archive[pos + 110:pos + 110 + namesize - 1]
            owners.append((name, fields[2], fields[3]))
            pos += 110 + namesize
            pos += -pos % 4
            pos += filesize
            pos += -pos % 4
            if name == b'TRAILER!!!':
                break
        check('overlay: every entry is owned by uid 0, gid 0, and the archive ends in its trailer',
              owners[-1][0] == b'TRAILER!!!' and all(u == 0 and g == 0 for _, u, g in owners) and len(owners) >= 6)
        (stage / 'link').symlink_to('run.dom')
        check('overlay: a symlink in the stage is refused', raises(tp.overlay, stage))
        # 2. the boot words
        check('cpu: the twin\'s properties', tp.cpu_string(extra='') ==
              'rv64,sstc=false,x-capstone-trap-route=true,x-capstone-supervisor-refs=true,x-capstone-raw-moves=true')
        check('cpu: x-capstone-supervisor-slots is refused',
              raises(tp.cpu_string, extra='x-capstone-test-csrs=false,x-capstone-supervisor-slots=32'))
        check('cpu: another property is appended', tp.cpu_string(extra='svadu=false').endswith(',svadu=false'))
        check('kernel: a capstone_vm word is refused', raises(tp.kernel_arguments, ['capstone_vm.unpinned=1']))
        check('kernel: sublet words are kept after the loader word',
              tp.kernel_arguments(['sublet.node_max_pages=6'])[-2:] == ['sublet.dom_binfmt=1', 'sublet.node_max_pages=6'])
        # 3. substitute
        check('substitute: replaces a line that occurs once', tp.substitute('a\nb\n', 'b\n', 'c\n') == 'a\nc\n')
        check('substitute: refuses a line that occurs nowhere', raises(tp.substitute, 'a\n', 'b\n', 'c\n'))
        check('substitute: refuses a line that occurs twice', raises(tp.substitute, 'b\nb\n', 'b\n', 'c\n'))
        # 4. route_verified
        sha, other = 'a' * 64, 'b' * 64
        log2 = f'x\nTRAP_ROUTE:{sha}\ny\nTRAP_ROUTE:{sha}\n'
        check('route: two lines of the Image, two boots', tp.route_verified(log2, sha, 2))
        check('route: two lines, one boot', not tp.route_verified(log2, sha, 1))
        check('route: a line of another Image', not tp.route_verified(log2 + f'TRAP_ROUTE:{other}\n', sha))
        check('route: no line', not tp.route_verified('x\n', sha))
        # 5. check_image
        cases = [('the trap shape', elf(), True),
                 ('the trap shape with a valid .capstone_domreq', elf(domreq=(tp.DOM_REQ_MAGIC, 4096 + 256, 4096)), True),
                 ('a module-route image (.capstone_virtual)', elf(virtual=True), False),
                 ('another machine (RISC-V 243)', elf(machine=243), False),
                 ('a third PT_LOAD', elf(loads=3), False),
                 ('a .capstone_domreq with another magic', elf(domreq=(1, 4096 + 256, 4096)), False),
                 ('a .capstone_domreq whose stack exceeds its data', elf(domreq=(tp.DOM_REQ_MAGIC, 4096, 8192)), False)]
        for name, data, ok in cases:
            p = t / 'image.dom'
            p.write_bytes(data)
            problems = tp.check_image(p)
            check(f'image: {name}: {"admitted" if ok else "refused"} ({"; ".join(problems) or "no problem"})',
                  (not problems) == ok)
        # 6. the kit
        (t / 'mod/images').mkdir(parents=True)
        (t / 'mod/images/rootfs.ext2').write_bytes(b'')
        check('kit: a module-route images/ directory is refused', raises(tp.check_images, t / 'mod/images'))
        (t / 'mod/adapter').mkdir()
        (t / 'mod/adapter/capstone-vexec').write_bytes(b'\x7fELF\2\1\1')
        check('kit: the module launcher binary is refused as capstone-vexec', raises(tp.check_adapter, t / 'mod/adapter'))
        (t / 'mod/adapter/capstone-vexec').write_bytes(tp.LAUNCHER_SOURCE.read_bytes())
        check('kit: trap-vexec.sh is accepted', not raises(tp.check_adapter, t / 'mod/adapter'))
        check('kit: capstone-job is required when asked for', raises(tp.check_adapter, t / 'mod/adapter', job=True))
        # 7. native_platform: the older names, answered by trap_platform
        import native_platform as nap
        check('native_platform: its names resolve through trap_platform',
              nap.LAUNCHER == tp.LAUNCHER and nap.kernel_arguments(1, ['sublet.node_max_pages=6'])[-1] ==
              'sublet.node_max_pages=6' and nap.leave('X_') == tp.leave('X_') and nap.admit().endswith('|| exit 1'))
        check('native_platform: a capstone_vm word is refused, not dropped',
              raises(nap.kernel_arguments, 1, ['capstone_vm.node_max_pages=6']))
        (t / 'mod/images/rootfs.cpio').write_bytes(b'070701')
        (t / 'mod/images/rootfs.ext2').unlink()

        class Refused(Exception):
            pass

        class Parser:
            def error(self, message):
                raise Refused(message)
        try:
            tp.refuse_trap_kit(t / 'mod/images', Parser(), 'a module-only runner')
            refused = False
        except Refused:
            refused = True
        check('refuse_trap_kit: a module-only runner refuses a trap images/ directory', refused)
        (t / 'mod/images/rootfs.ext2').write_bytes(b'')
        try:
            tp.refuse_trap_kit(t / 'mod/images', Parser(), 'a module-only runner')
            passed = True
        except Refused:
            passed = False
        check('refuse_trap_kit: and passes a module one (rootfs.ext2 present)', passed)
    print(f'{total - failed}/{total} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
