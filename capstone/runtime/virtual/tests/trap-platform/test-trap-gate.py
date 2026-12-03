#!/usr/bin/env python3
"""Host test of trap_gate.py: every refusal fires on the case that must trip it, and passes the case that must not.

  python3 capstone/runtime/virtual/tests/trap-platform/test-trap-gate.py

  1. The initramfs overlay (newc): host cpio extracts it to the stage's bytes and modes under /stage, and every entry
     names uid 0 and gid 0 (a user-owned setuid busybox ran with that user's euid on 2026-11-25).
  2. The boot words: a module-route CPU property or kernel parameter is refused; the trap route's own are kept.
  3. substitute() refuses an edit that matches no line or two.
  4. route_verified(): the route lines must name the booted Image, one per boot.
  5. check_image() (the dom_parse preflight) on synthesized ELF images: the trap shape passes, with or without a valid
     .capstone_domreq; a module-route image (.capstone_virtual), another machine, a third PT_LOAD and a bad
     .capstone_domreq are refused.
  6. check_images() refuses a module-route images/ directory, and check_adapter() the module launcher.
  7. trap_platform.py, the evaluation's platform, keeps the names its corpus tools import; it shares the launcher and
     the wide-grants word with trap_gate.py, and native_platform.py re-exports them; a capstone_vm kernel word is
     translated or dropped there and refused here; check_images() refuses trap_platform.py's kit and says so.
"""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import trap_gate as tg  # noqa: E402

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
        archive = tg.newc(tg.overlay(stage))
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
              (out / 'init').read_text() == tg.INIT_SCRIPT and (out / 'init').stat().st_mode & 0o111 == 0o111)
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
        check('overlay: a symlink in the stage is refused', raises(tg.overlay, stage))
        # 2. the boot words
        check('cpu: the twin\'s properties', tg.cpu_string(extra='') ==
              'rv64,sstc=false,x-capstone-trap-route=true,x-capstone-supervisor-refs=true,x-capstone-raw-moves=true')
        check('cpu: x-capstone-supervisor-slots is refused',
              raises(tg.cpu_string, extra='x-capstone-test-csrs=false,x-capstone-supervisor-slots=32'))
        check('cpu: another property is appended', tg.cpu_string(extra='svadu=false').endswith(',svadu=false'))
        check('kernel: a capstone_vm word is refused', raises(tg.kernel_arguments, ['capstone_vm.unpinned=1']))
        check('kernel: sublet words are kept after the loader word',
              tg.kernel_arguments(['sublet.node_max_pages=6'])[-2:] == ['sublet.dom_binfmt=1', 'sublet.node_max_pages=6'])
        # 3. substitute
        check('substitute: replaces a line that occurs once', tg.substitute('a\nb\n', 'b\n', 'c\n') == 'a\nc\n')
        check('substitute: refuses a line that occurs nowhere', raises(tg.substitute, 'a\n', 'b\n', 'c\n'))
        check('substitute: refuses a line that occurs twice', raises(tg.substitute, 'b\nb\n', 'b\n', 'c\n'))
        # 4. route_verified
        sha, other = 'a' * 64, 'b' * 64
        log2 = f'x\nTRAP_ROUTE:{sha}\ny\nTRAP_ROUTE:{sha}\n'
        check('route: two lines of the Image, two boots', tg.route_verified(log2, sha, 2))
        check('route: two lines, one boot', not tg.route_verified(log2, sha, 1))
        check('route: a line of another Image', not tg.route_verified(log2 + f'TRAP_ROUTE:{other}\n', sha))
        check('route: no line', not tg.route_verified('x\n', sha))
        # 5. check_image
        cases = [('the trap shape', elf(), True),
                 ('the trap shape with a valid .capstone_domreq', elf(domreq=(tg.DOM_REQ_MAGIC, 4096 + 256, 4096)), True),
                 ('a module-route image (.capstone_virtual)', elf(virtual=True), False),
                 ('another machine (RISC-V 243)', elf(machine=243), False),
                 ('a third PT_LOAD', elf(loads=3), False),
                 ('a .capstone_domreq with another magic', elf(domreq=(1, 4096 + 256, 4096)), False),
                 ('a .capstone_domreq whose stack exceeds its data', elf(domreq=(tg.DOM_REQ_MAGIC, 4096, 8192)), False)]
        for name, data, ok in cases:
            p = t / 'image.dom'
            p.write_bytes(data)
            problems = tg.check_image(p)
            check(f'image: {name}: {"admitted" if ok else "refused"} ({"; ".join(problems) or "no problem"})',
                  (not problems) == ok)
        # 6. the kit
        (t / 'mod/images').mkdir(parents=True)
        (t / 'mod/images/rootfs.ext2').write_bytes(b'')
        check('kit: a module-route images/ directory is refused', raises(tg.check_images, t / 'mod/images'))
        (t / 'mod/adapter').mkdir()
        (t / 'mod/adapter/capstone-vexec').write_bytes(b'\x7fELF\2\1\1')
        check('kit: the module launcher binary is refused as capstone-vexec', raises(tg.check_adapter, t / 'mod/adapter'))
        (t / 'mod/adapter/capstone-vexec').write_bytes(tg.LAUNCHER_SOURCE.read_bytes())
        check('kit: trap-vexec.sh is accepted', not raises(tg.check_adapter, t / 'mod/adapter'))
        check('kit: capstone-job is required when asked for', raises(tg.check_adapter, t / 'mod/adapter', job=True))
        # 7. trap_platform.py, the evaluation's platform, beside this one
        import trap_platform
        import native_platform as nap
        surface = ('STEP_LIMIT', 'RESTART', 'step_lines', 'run_programs', 'run_with_restarts', 'translate_kernel_word',
                   'make_kit', 'boot', 'drive', 'kit_paths')
        check('trap_platform: the corpus tools\' names are there (virtualvm.py, boardvm.py, run-evaluation.sh)',
              all(hasattr(trap_platform, n) for n in surface))
        check('trap_platform and trap_gate: one launcher file and one wide-grants word; native_platform re-exports them',
              trap_platform.LAUNCHER == tg.LAUNCHER == nap.LAUNCHER and trap_platform.LAUNCHER_SOURCE ==
              tg.LAUNCHER_SOURCE and trap_platform.WIDE_GRANTS == tg.WIDE_GRANTS == nap.WIDE_GRANTS)
        word = ['capstone_vm.dom_null=1']
        translated = [] if raises(nap.kernel_arguments, 1, word) else nap.kernel_arguments(1, word)
        check('a capstone_vm word: trap_platform translates or drops it, trap_gate refuses it',
              'sublet.dom_null=1' in translated and raises(tg.kernel_arguments, word))
        (t / 'eval/images').mkdir(parents=True)
        (t / 'eval/images/initramfs.cpio.gz').write_bytes(b'')
        try:
            tg.check_images(t / 'eval/images')
            hint = ''
        except FileNotFoundError as e:
            hint = str(e)
        check('kit: trap_platform.py\'s images/ directory is refused, and the refusal names it',
              'initramfs.cpio.gz' in hint)
        (t / 'mod/images/rootfs.cpio').write_bytes(b'070701')
        (t / 'mod/images/rootfs.ext2').unlink()

        class Refused(Exception):
            pass

        class Parser:
            def error(self, message):
                raise Refused(message)
        try:
            tg.refuse_trap_kit(t / 'mod/images', Parser(), 'a module-only runner')
            refused = False
        except Refused:
            refused = True
        check('refuse_trap_kit: a module-only runner refuses a trap images/ directory', refused)
        (t / 'mod/images/rootfs.ext2').write_bytes(b'')
        try:
            tg.refuse_trap_kit(t / 'mod/images', Parser(), 'a module-only runner')
            passed = True
        except Refused:
            passed = False
        check('refuse_trap_kit: and passes a module one (rootfs.ext2 present)', passed)
    print(f'{total - failed}/{total} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
