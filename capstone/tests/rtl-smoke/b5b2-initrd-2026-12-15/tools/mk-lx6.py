"""mk-lx6.py OUT: run_sup_bare-linux6.py = run_sup_bare-linux5.py (d581c5ae3c9756ae) plus an external initrd (LX_INITRD).
Every substitution is asserted to match exactly once."""
import hashlib, sys
X = '<HDD>/capstone/b5b2linux'
src = open(f'{X}/run_sup_bare-linux5.py').read()
assert hashlib.sha256(src.encode()).hexdigest()[:16] == 'd581c5ae3c9756ae'
def sub(old, new, s):
    n = s.count(old); assert n == 1, (n, old[:80]); return s.replace(old, new)
s = src
s = sub('"""run_sup_bare-linux5.py : ',
        '"""run_sup_bare-linux6.py : run_sup_bare-linux5.py (d581c5ae3c9756ae) plus an EXTERNAL INITRD for payloads over the\n'
        '26,000,000 B cap (P1\'s route, train PREREG Addenda 229/231; board lane 2026-12-15). LX_INITRD=<path>:<sha256>:<addr>.\n'
        'On the host, before the console is touched: the file\'s sha256 must equal <sha256>, and the firmware must hold exactly\n'
        'one device tree whose bootargs carry exactly one initrdmem=<addr>,<size> equal to this file\'s address and byte size.\n'
        'A firmware whose DTB names initrdmem while LX_INITRD is unset is refused too. Either refusal is a HARD STOP (rc 1).\n'
        'On the board: the file is uploaded under ir-<sha12>.bin after the firmware, and JTAG-loaded at <addr> after the\n'
        'firmware\'s load_image and before `continue`; OpenOCD\'s "<n> bytes written at address <a>" must name exactly the size\n'
        'and the address, else HARD STOP (rc 1) with no continue. Without LX_INITRD the sequence is linux5\'s.\n'
        'run_sup_bare-linux5.py : ', s)
s = sub('import itertools, os, sys, time, pathlib, hashlib\n',
        'import itertools, os, sys, time, pathlib, hashlib, re, struct\n', s)
s = sub('BOUND = float(os.environ.get("LX_BOUND", "900"))\n',
        'BOUND = float(os.environ.get("LX_BOUND", "900"))\n'
        'INITRD = os.environ.get("LX_INITRD", "")\n', s)
helpers = '''

def fdt_initrdmem(data):
    """(count of device trees, list of initrdmem=(addr, size) found in the single tree's bytes)."""
    trees = []; i = data.find(b'\\xd0\\x0d\\xfe\\xed')
    while i >= 0:
        sz = struct.unpack('>I', data[i+4:i+8])[0]
        if 0x400 < sz < 0x100000:
            trees.append(data[i:i+sz])
        i = data.find(b'\\xd0\\x0d\\xfe\\xed', i + 4)
    if len(trees) != 1:
        return len(trees), []
    return 1, [(int(a, 0), int(b, 0)) for a, b in re.findall(rb'initrdmem=(0x[0-9a-fA-F]+|[0-9]+),(0x[0-9a-fA-F]+|[0-9]+)', trees[0])]


def initrd_gate(data):
    """None, or (path, bytes, sha, addr, store name). Raises SystemExit-free: returns 'STOP: ...' strings on refusal."""
    n, im = fdt_initrdmem(data)
    if not INITRD:
        if im:
            return f"HARD STOP: the firmware's DTB names initrdmem={im[0][0]:#x},{im[0][1]} but LX_INITRD is not set"
        return None
    parts = INITRD.rsplit(':', 2)
    if len(parts) != 3:
        return f"HARD STOP: LX_INITRD is not <path>:<sha256>:<addr>: {INITRD!r}"
    p, want, a = pathlib.Path(parts[0]), parts[1], int(parts[2], 0)
    if not p.is_file():
        return f"HARD STOP: initrd {p} does not exist"
    b = p.read_bytes(); h = hashlib.sha256(b).hexdigest()
    if h != want:
        return f"HARD STOP: initrd {p.name} sha256 {h[:16]} is not {want[:16]}"
    if n != 1:
        return f"HARD STOP: the firmware holds {n} device trees, not exactly one"
    if im != [(a, len(b))]:
        return f"HARD STOP: the DTB's initrdmem {[(hex(x), y) for x, y in im]} is not exactly [({a:#x}, {len(b)})] (this initrd)"
    return (p, b, h, a, "ir-" + h[:12] + ".bin")


def upload(console, name, path):
    for attempt in range(1, 4):
        try:
            t0 = time.time(); console.upload_boot_image(name, str(path)); log(f"upload {name} complete ({time.time() - t0:.0f} s)"); return True
        except Exception as e:
            log(f"upload {name} failed (attempt {attempt}): {e}")
            if not getattr(console.sio, "connected", False):
                try: console.connect(); time.sleep(1.0)
                except Exception as e2: log(f"reconnect failed: {e2}")
            time.sleep(3.0)
    return False


def main():'''
s = sub('\n\ndef main():', helpers, s)
s = sub('''    log(f"image {IMG.name} sha256 {h[:16]} ({len(data)} bytes) -> store name {name}")
''', '''    log(f"image {IMG.name} sha256 {h[:16]} ({len(data)} bytes) -> store name {name}")
    ir = initrd_gate(data)
    if isinstance(ir, str):
        log(ir); return 1
    if ir:
        log(f"initrd {ir[0].name} sha256 {ir[2][:16]} ({len(ir[1])} bytes) -> store name {ir[4]}, load at {ir[3]:#x}; the DTB's initrdmem matches")
''', s)
s = sub('''            log("HARD STOP: upload failed on every attempt"); return 1
''', '''            log("HARD STOP: upload failed on every attempt"); return 1
        if ir and not upload(console, ir[4], ir[0]):
            log("HARD STOP: the initrd upload failed on every attempt"); return 1
''', s)
s = sub('''        log(f"load complete ({time.time() - t0:.0f} s)")
''', '''        log(f"load complete ({time.time() - t0:.0f} s)")
        if ir:
            stopcheck("before the initrd load"); t0 = time.time()
            # ~130 KiB/s measured (P1, 19,566,088 B in 147 s); budget at 100 KiB/s plus a minute (perf/initrd).
            wo = console.gdb_cmd(f"monitor load_image images/{ir[4]} {ir[3]:#x} bin", P, timeout=60.0 + len(ir[1]) / (100 * 1024))
            m = re.search(r"(\\d+) bytes written at address (0x[0-9a-fA-F]+)", wo or "")
            if not m or int(m.group(1)) != len(ir[1]) or int(m.group(2), 16) != ir[3]:
                log(f"HARD STOP: initrd load: expected {len(ir[1])} bytes at {ir[3]:#x}, OpenOCD said {m.group(0) if m else None!r}; no continue"); return 1
            log(f"initrd load complete ({time.time() - t0:.0f} s): {m.group(0)}")
''', s)
open(sys.argv[1], 'w').write(s)
print(hashlib.sha256(s.encode()).hexdigest()[:16])
